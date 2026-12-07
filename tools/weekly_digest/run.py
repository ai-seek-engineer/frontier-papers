#!/usr/bin/env python3
"""Hybrid Weekly AI Paper Digest pipeline (AI Infra + Agent Engineering).

Python handles deterministic fetch, SQLite dedup, rule prefilter, HTML full-text enrichment,
validation, Hugo smoke check, and git publish; Antigravity (`agy -p` + `run_workflow`) handles
parallel Top-15 deep reading and final Gemini synthesis.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parent.parent
sys.path.insert(0, str(TOOL_DIR))

from enrich import enrich_top_candidates
from fetch import fetch_arxiv, fetch_hf_daily_papers, fetch_rss_blogs
from prefilter import prefilter_candidates
from prompts import (
    BATCH_READER_SCHEMA,
    build_batch_reader_prompt,
    build_repair_prompt,
    build_synthesizer_prompt_template,
)
from publish import git_publish_weekly
from store import HistoryStore, normalize_arxiv_id
from triage import resolve_agy_bin, run_triage
from validate import run_hugo_build_check, sanitize_markdown, validate_markdown

STAGES = ["fetch", "prefilter", "triage", "enrich", "synthesize", "validate", "publish"]


def latest_saturday(today: dt.date | None = None) -> dt.date:
    """Return the most recent Saturday <= today (Python weekday(): Mon=0 ... Sat=5, Sun=6)."""
    d = today or dt.date.today()
    days_since_sat = (d.weekday() - 5) % 7
    return d - dt.timedelta(days=days_since_sat)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_agy_workflow(
    work_dir: Path,
    workflow_input_path: Path,
    week_date: str,
    cfg: dict[str, Any],
) -> None:
    agy_bin = resolve_agy_bin(cfg)
    synth_cfg = cfg["synthesize"]
    model = synth_cfg.get("agy_model", "gemini-4-hydrogen-high")
    timeout = synth_cfg.get("timeout", "1200s")
    workflow_script = TOOL_DIR / "agy_workflow.py"

    prompt = (
        f"Call the `run_workflow` tool once with:\n"
        f"- ScriptPath: {workflow_script}\n"
        f"- Args: {json.dumps({'input_path': str(workflow_input_path)})}\n"
        f"- Description: \"Weekly AI Infra & Agent Digest ({week_date})\"\n\n"
        f"Wait for the workflow background task to finish completely, verify it succeeded, "
        f"and then reply with the exact string WORKFLOW_DONE. Do not edit any other files."
    )

    cmd = [
        agy_bin,
        "-p",
        prompt,
        "--model",
        model,
        "--dangerously-skip-permissions",
        "--output-format",
        "json",
        "--print-timeout",
        timeout,
    ]
    print(f"[synthesize] Invoking agy run_workflow (model={model}, reader_tier={synth_cfg.get('reader_model_tier', 'flash')}) ...")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"agy workflow failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )

    envelope = json.loads(proc.stdout)
    if envelope.get("status") != "SUCCESS":
        raise RuntimeError(f"agy workflow returned non-success envelope: {envelope}")

    usage = envelope.get("usage") or {}
    print(
        f"[synthesize] agy workflow completed in {envelope.get('duration_seconds', 0):.1f}s "
        f"(tokens: in={usage.get('input_tokens', 0)}, out={usage.get('output_tokens', 0)})"
    )


def _run_agy_repair(
    draft_md: str,
    errors: list[str],
    allowed_items: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> str:
    agy_bin = resolve_agy_bin(cfg)
    model = cfg["synthesize"].get("repair_model", cfg["synthesize"].get("agy_model", "gemini-4-hydrogen-high"))
    prompt = build_repair_prompt(draft_md, errors, allowed_items)
    cmd = [
        agy_bin,
        "-p",
        prompt,
        "--model",
        model,
        "--output-format",
        "json",
        "--disable-slash-commands",
        "--print-timeout",
        "240s",
    ]
    print(f"[validate] Running targeted repair via agy -p (model={model}) ...")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"agy repair failed (rc={proc.returncode}): {proc.stderr[-1000:]}")
    envelope = json.loads(proc.stdout)
    if envelope.get("status") != "SUCCESS":
        raise RuntimeError(f"agy repair non-success: {envelope}")
    return sanitize_markdown(envelope.get("response", ""))


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Weekly AI Infra & Agent Paper Digest.")
    parser.add_argument(
        "--date",
        default=None,
        help="Target Saturday date YYYY-MM-DD (default: most recent Saturday <= today).",
    )
    parser.add_argument(
        "--from-stage",
        choices=STAGES,
        default="fetch",
        help="Resume pipeline from this stage using cached artifacts.",
    )
    parser.add_argument(
        "--config",
        default=str(TOOL_DIR / "config.json"),
        help="Path to JSON config file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and validate content/weekly/YYYY-MM-DD.md without git commit/push.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Commit and git push content/weekly/YYYY-MM-DD.md after passing all gates.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing content/weekly/YYYY-MM-DD.md.",
    )
    parser.add_argument(
        "--record-history",
        action="store_true",
        help="Record covered IDs and weekly stats into SQLite even without --push (useful for sequential backfill).",
    )
    args = parser.parse_args()

    if args.dry_run and args.push:
        parser.error("--dry-run and --push are mutually exclusive.")

    cfg = _read_json(Path(args.config))
    target_dt = dt.date.fromisoformat(args.date) if args.date else latest_saturday()
    week_date = target_dt.isoformat()
    window_days = int(cfg.get("window_days", 7))
    grace_days = int(cfg.get("grace_days", 2))
    window_start_dt = target_dt - dt.timedelta(days=window_days)
    fetch_start_dt = window_start_dt - dt.timedelta(days=grace_days)

    start_date = window_start_dt.isoformat()
    end_date = week_date

    cache_root = TOOL_DIR / ".cache"
    work_dir = cache_root / week_date
    work_dir.mkdir(parents=True, exist_ok=True)
    target_md = REPO_ROOT / "content" / "weekly" / f"{week_date}.md"

    if target_md.exists() and not args.force and args.from_stage == "fetch":
        print(f"[info] {target_md} already exists. Pass --force to overwrite or --from-stage to resume.")
        return 0

    start_idx = STAGES.index(args.from_stage)
    print(f"=== Weekly Digest Pipeline: {week_date} (window {start_date} ~ {end_date}, from_stage={args.from_stage}) ===")

    # Initialize & seed SQLite history DB
    store = HistoryStore(cache_root / "history.db")
    try:
        seeded = store.seed_from_weekly_dir(REPO_ROOT / "content" / "weekly")
        if seeded > 0:
            print(f"[store] Seeded {seeded} historical paper citations from content/weekly/")
        past_covered = store.get_recently_covered_ids(week_date, weeks=int(cfg.get("dedup_weeks", 8)))
        recent_stats = store.get_recent_weekly_stats(week_date, limit=4)
        print(f"[store] Loaded {len(past_covered)} recently covered IDs (last {cfg.get('dedup_weeks', 8)} weeks)")

        raw_path = work_dir / "01_raw.json"
        shortlist_path = work_dir / "02_shortlist.json"
        stats_path = work_dir / "02_stats.json"
        top_k_path = work_dir / "03_topk.json"
        enriched_path = work_dir / "04_enriched.json"
        workflow_input_path = work_dir / "05_workflow_input.json"
        reader_results_path = work_dir / "05_reader_results.json"
        draft_path = work_dir / "05_draft.md"

        # Stage 1: Fetch
        if start_idx <= STAGES.index("fetch"):
            papers_map = fetch_arxiv(
                categories=cfg["arxiv_categories"],
                fetch_start=fetch_start_dt,
                window_start=window_start_dt,
                window_end=target_dt,
                max_per_category=int(cfg.get("max_results_per_category", 350)),
                page_size=int(cfg.get("arxiv_page_size", 100)),
                delay_seconds=float(cfg.get("arxiv_delay_seconds", 3.0)),
            )
            fetch_hf_daily_papers(papers_map, fetch_start_dt, window_start_dt, target_dt)
            blog_posts = fetch_rss_blogs(cfg.get("rss_feeds", []), fetch_start_dt, window_start_dt, target_dt)
            raw_items = list(papers_map.values()) + blog_posts
            _write_json(raw_path, raw_items)
            print(f"[fetch] Saved {len(raw_items)} total raw items -> {raw_path}")
        else:
            raw_items = _read_json(raw_path)

        # Stage 2: Dedup + Deterministic Prefilter
        if start_idx <= STAGES.index("prefilter"):
            shortlist, stats = prefilter_candidates(raw_items, past_covered, cfg)
            _write_json(shortlist_path, shortlist)
            _write_json(stats_path, stats)
        else:
            shortlist = _read_json(shortlist_path)
            stats = _read_json(stats_path)

        if not shortlist:
            raise RuntimeError("Prefilter returned 0 candidates; aborting.")

        # Stage 3: Model Triage (60-80 -> Top 15)
        if start_idx <= STAGES.index("triage"):
            top_items = run_triage(shortlist, start_date, end_date, work_dir, cfg)
            _write_json(top_k_path, top_items)
        else:
            top_items = _read_json(top_k_path)

        # Stage 4: Full-Text HTML & GitHub Enrichment
        if start_idx <= STAGES.index("enrich"):
            enriched_items = enrich_top_candidates(top_items, work_dir / "dossiers", cfg)
            _write_json(enriched_path, enriched_items)
        else:
            enriched_items = _read_json(enriched_path)

        # Stage 5: agy run_workflow (batched parallel deep read + final synthesis)
        if start_idx <= STAGES.index("synthesize"):
            batch_size = max(1, int(cfg["synthesize"].get("reader_batch_size", 5)))
            wf_batches = []
            for b_idx, offset in enumerate(range(0, len(enriched_items), batch_size), start=1):
                chunk = enriched_items[offset : offset + batch_size]
                batch_entries = [
                    (item, Path(item["dossier_path"]).read_text(encoding="utf-8"))
                    for item in chunk
                ]
                wf_batches.append(
                    {
                        "batch_index": b_idx,
                        "paper_ids": [item["id"] for item in chunk],
                        "batch_prompt": build_batch_reader_prompt(batch_entries),
                    }
                )
            synth_template = build_synthesizer_prompt_template(
                start_date=start_date,
                end_date=end_date,
                stats=stats,
                recent_stats=recent_stats,
                past_covered_ids=past_covered,
            )
            wf_payload = {
                "batches": wf_batches,
                "batch_reader_schema": BATCH_READER_SCHEMA,
                "reader_model_tier": cfg["synthesize"].get("reader_model_tier", "flash"),
                "writer_model_tier": cfg["synthesize"].get("writer_model_tier", "inherit"),
                "reader_results_path": str(reader_results_path),
                "draft_output_path": str(draft_path),
                "synthesizer_prompt_template": synth_template,
            }
            _write_json(workflow_input_path, wf_payload)
            _run_agy_workflow(work_dir, workflow_input_path, week_date, cfg)
            if not draft_path.exists():
                raise RuntimeError(f"Workflow completed but did not produce {draft_path}")

        # Stage 6: Deterministic Validation, Repair Loop & Hugo Build Gate
        if start_idx <= STAGES.index("validate"):
            draft_md = sanitize_markdown(draft_path.read_text(encoding="utf-8"))
            max_repairs = int(cfg["synthesize"].get("max_repair_attempts", 2))
            errors, metrics = validate_markdown(draft_md, enriched_items, past_covered)

            attempt = 0
            while errors and attempt < max_repairs:
                attempt += 1
                print(f"[validate] Attempt {attempt}/{max_repairs} failed with {len(errors)} error(s):")
                for e in errors:
                    print(f"  - {e}")
                draft_md = _run_agy_repair(draft_md, errors, enriched_items, cfg)
                draft_path.write_text(draft_md, encoding="utf-8")
                errors, metrics = validate_markdown(draft_md, enriched_items, past_covered)

            if errors:
                print("[validate][FAIL] Validation errors remain after repairs:")
                for e in errors:
                    print(f"  - {e}")
                return 1

            print(
                f"[validate] Markdown gate PASSED: {metrics['chars']} chars, {metrics['lines']} lines, "
                f"CJK={metrics['cjk_ratio']:.1%}, arXiv={metrics['cited_arxiv_count']}, links={metrics['cited_urls_count']}"
            )

            # Write to content/weekly/YYYY-MM-DD.md and verify Hugo build (rollback if Hugo fails)
            existed_before = target_md.exists()
            prev_content = target_md.read_text(encoding="utf-8") if existed_before else None
            target_md.parent.mkdir(parents=True, exist_ok=True)
            target_md.write_text(draft_md, encoding="utf-8")

            hugo_errors = run_hugo_build_check(REPO_ROOT, week_date)
            if hugo_errors:
                if existed_before and prev_content is not None:
                    target_md.write_text(prev_content, encoding="utf-8")
                else:
                    target_md.unlink(missing_ok=True)
                for e in hugo_errors:
                    print(f"[validate][FAIL] {e}")
                return 1

            print(f"[validate] Hugo build check PASSED -> {target_md}")

        # Stage 7: Publish & History Recording
        final_md = target_md.read_text(encoding="utf-8")
        _, final_metrics = validate_markdown(final_md, enriched_items, past_covered)

        if args.push:
            pub_cfg = cfg.get("publish", {})
            git_publish_weekly(
                repo_root=REPO_ROOT,
                target_md=target_md,
                week_date=week_date,
                branch=pub_cfg.get("branch", "main"),
                remote=pub_cfg.get("remote", "origin"),
            )

        if args.push or args.record_history:
            by_id = {
                normalize_arxiv_id(i["id"]): i
                for i in enriched_items
                if not str(i["id"]).startswith("blog:")
            }
            covered_records = [
                (
                    aid,
                    by_id.get(aid, {}).get("title", ""),
                    by_id.get(aid, {}).get("url", f"https://arxiv.org/abs/{aid}"),
                )
                for aid in final_metrics.get("cited_arxiv_ids", [])
            ]
            store.record_week(
                week_date=week_date,
                start_date=start_date,
                end_date=end_date,
                covered_items=covered_records,
                total_fetched=stats["total_fetched"],
                ai_infra_count=stats["ai_infra_matched"],
                agent_eng_count=stats["agent_eng_matched"],
                top_list_count=final_metrics.get("cited_arxiv_count", 0),
            )
            print(f"[store] Recorded {len(covered_records)} published citations & stats for {week_date}.")

        if not args.push:
            print(f"[done] Dry-run / local mode finished. Review {target_md}, then run with --push or git push manually.")

        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
