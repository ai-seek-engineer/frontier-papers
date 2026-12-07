"""Stage 3b triage: narrow ~60-80 prefiltered candidates to Top K via agy -p or OpenAI-compatible API."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from prompts import TRIAGE_SCHEMA, build_triage_prompt


def resolve_agy_bin(cfg: dict[str, Any]) -> str:
    configured = cfg.get("agy_bin") or os.environ.get("AGY_BIN")
    if configured and Path(configured).exists():
        return configured
    found = shutil.which("agy")
    if found:
        return found
    home_local = Path.home() / ".local" / "bin" / "agy"
    if home_local.exists():
        return str(home_local)
    raise FileNotFoundError("Could not locate `agy` binary in PATH or ~/.local/bin/agy")


def _triage_via_agy(
    prompt: str,
    cfg: dict[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    agy_bin = resolve_agy_bin(cfg)
    triage_cfg = cfg["triage"]
    model = triage_cfg.get("agy_model", "gemini-4-hydrogen-medium")
    timeout = triage_cfg.get("timeout", "180s")

    schema_file = work_dir / "triage_schema.json"
    schema_file.write_text(json.dumps(TRIAGE_SCHEMA, ensure_ascii=False), encoding="utf-8")

    cmd = [
        agy_bin,
        "-p",
        prompt,
        "--model",
        model,
        "--output-format",
        "json",
        "--json-schema",
        str(schema_file),
        "--disable-slash-commands",
        "--print-timeout",
        timeout,
    ]
    print(f"[triage] Running agy -p with model={model} ...")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"agy triage failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )

    envelope = json.loads(proc.stdout)
    if envelope.get("status") != "SUCCESS":
        raise RuntimeError(f"agy triage non-success status: {envelope}")

    structured = envelope.get("structured_output")
    if isinstance(structured, dict) and "selected" in structured:
        return structured
    return json.loads(envelope.get("response", "{}"))


def _triage_via_openai(prompt: str, cfg: dict[str, Any]) -> dict[str, Any]:
    triage_cfg = cfg["triage"]
    base_url = triage_cfg["openai_base_url"].rstrip("/")
    api_key_env = triage_cfg.get("openai_api_key_env", "OPENAI_API_KEY")
    api_key = os.environ.get(api_key_env, "")
    model = triage_cfg["openai_model"]
    if not base_url or not model:
        raise ValueError("openai_base_url and openai_model must be set when triage.backend='openai'")

    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": "Return strict JSON matching {\"selected\": [{\"id\": str, \"domain\": \"ai_infra\"|\"agent_eng\", \"priority_score\": number, \"reason\": str}]}.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    print(f"[triage] Calling OpenAI-compatible API {base_url} model={model} ...")
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def run_triage(
    candidates: list[dict[str, Any]],
    start_date: str,
    end_date: str,
    work_dir: Path,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Select Top K candidates from prefiltered shortlist and attach triage annotations."""
    top_k = int(cfg["triage"].get("top_k", 15))
    if len(candidates) <= top_k:
        out = []
        for idx, c in enumerate(candidates):
            rec = dict(c)
            rec["triage_domain"] = c["primary_domain"]
            rec["triage_priority"] = round(10.0 - idx * 0.2, 2)
            rec["triage_reason"] = "Shortlist size <= top_k; kept directly."
            out.append(rec)
        return out

    prompt = build_triage_prompt(candidates, top_k=top_k, start_date=start_date, end_date=end_date)
    backend = cfg["triage"].get("backend", "agy")

    if backend == "openai":
        parsed = _triage_via_openai(prompt, cfg)
    else:
        parsed = _triage_via_agy(prompt, cfg, work_dir)

    by_id = {c["id"]: c for c in candidates}
    selected_records: list[dict[str, Any]] = []
    seen: set[str] = set()

    for entry in parsed.get("selected", []):
        cid = str(entry.get("id", "")).strip()
        if cid not in by_id or cid in seen:
            continue
        seen.add(cid)
        rec = dict(by_id[cid])
        rec["triage_domain"] = entry.get("domain", rec["primary_domain"])
        rec["triage_priority"] = float(entry.get("priority_score", 0.0))
        rec["triage_reason"] = str(entry.get("reason", ""))
        selected_records.append(rec)

    # Guardrail: backfill from deterministic score order if model returned fewer than min(10, top_k)
    if len(selected_records) < min(10, top_k):
        for c in candidates:
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            rec = dict(c)
            rec["triage_domain"] = c["primary_domain"]
            rec["triage_priority"] = float(c.get("total_score", 0.0))
            rec["triage_reason"] = "Deterministic score backfill"
            selected_records.append(rec)
            if len(selected_records) >= top_k:
                break

    selected_records.sort(key=lambda x: x["triage_priority"], reverse=True)
    selected_records = selected_records[:top_k]

    infra_n = sum(1 for r in selected_records if r["triage_domain"] == "ai_infra")
    agent_n = sum(1 for r in selected_records if r["triage_domain"] == "agent_eng")
    print(f"[triage] Selected Top {len(selected_records)} (ai_infra={infra_n}, agent_eng={agent_n})")
    return selected_records
