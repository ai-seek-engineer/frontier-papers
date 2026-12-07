"""Deterministic pre-filter, dedup guardrail, and weekly domain statistics."""

from __future__ import annotations

import math
import re
from typing import Any

from store import normalize_arxiv_id

ARCHIVAL_DUMP_RE = re.compile(
    r"\b(?:proceedings\s+of\s+(?:icml|neurips|iclr|acl|emnlp|cvpr)|"
    r"published\s+in\s+(?:icml|neurips|iclr|acl)\s+202[0-5]|"
    r"camera[- ]ready\s+proceedings)\b",
    re.IGNORECASE,
)


def _compile_kw_map(kw_map: dict[str, float]) -> list[tuple[re.Pattern[str], float, str]]:
    compiled = []
    for kw, weight in kw_map.items():
        escaped = re.escape(kw.lower())
        # Use word boundaries for short terms or pure alphanumeric tokens to avoid substring noise
        if len(kw) <= 4 or kw.replace("-", "").replace(" ", "").isalnum():
            pat = re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)
        else:
            pat = re.compile(escaped, re.IGNORECASE)
        compiled.append((pat, float(weight), kw))
    return compiled


def _score_text(text: str, patterns: list[tuple[re.Pattern[str], float, str]]) -> tuple[float, list[str]]:
    score = 0.0
    hits: list[str] = []
    for pat, weight, kw in patterns:
        if pat.search(text):
            score += weight
            hits.append(kw)
    return score, hits


def prefilter_candidates(
    raw_items: list[dict[str, Any]],
    recently_covered_ids: dict[str, str],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate, score for AI Infra & Agent Engineering, and return balanced shortlist + stats."""
    pf_cfg = cfg["prefilter"]
    infra_pats = _compile_kw_map(pf_cfg["ai_infra_keywords"])
    agent_pats = _compile_kw_map(pf_cfg["agent_eng_keywords"])
    excl_pats = _compile_kw_map(pf_cfg["exclude_keywords"])

    min_domain_score = float(pf_cfg.get("min_domain_score", 2.0))
    max_candidates = int(pf_cfg.get("max_candidates", 64))
    infra_share = float(pf_cfg.get("ai_infra_share", 0.55))

    dedup_excluded = 0
    ai_infra_pool: list[dict[str, Any]] = []
    agent_eng_pool: list[dict[str, Any]] = []
    overlap_count = 0

    for item in raw_items:
        item_id = item["id"]
        nid = normalize_arxiv_id(item_id) if not item_id.startswith("blog:") else item_id
        if nid in recently_covered_ids:
            dedup_excluded += 1
            continue

        title = item.get("title", "")
        abstract = item.get("abstract", "")
        comment = item.get("comment", "")
        cats = set(item.get("categories") or [])

        title_infra, t_infra_hits = _score_text(title, infra_pats)
        abs_infra, a_infra_hits = _score_text(abstract, infra_pats)
        infra_score = title_infra * 2.2 + abs_infra

        title_agent, t_agent_hits = _score_text(title, agent_pats)
        abs_agent, a_agent_hits = _score_text(abstract, agent_pats)
        agent_score = title_agent * 2.2 + abs_agent

        title_excl, t_excl_hits = _score_text(title, excl_pats)
        abs_excl, a_excl_hits = _score_text(abstract, excl_pats)
        excl_penalty = title_excl * 1.8 + abs_excl * 0.8

        # Domain hint bonus for curated blogs
        if item.get("source") == "blog":
            hint = item.get("domain_hint", "mixed")
            if hint == "ai_infra":
                infra_score += 4.0
            elif hint == "agent_eng":
                agent_score += 4.0
            else:
                infra_score += 1.5
                agent_score += 1.5

        # Category signal bonus
        if "cs.DC" in cats or "cs.OS" in cats:
            infra_score += 1.2
        if "cs.SE" in cats:
            agent_score += 0.8

        # Extra engineering signals
        bonus = 0.0
        if item.get("github_urls"):
            bonus += 1.8
        hf_upvotes = int(item.get("hf_upvotes") or 0)
        if hf_upvotes > 0:
            bonus += min(4.0, math.log1p(hf_upvotes))
        if item.get("window_tag") == "boundary":
            bonus -= 0.8
        if ARCHIVAL_DUMP_RE.search(comment):
            bonus -= 3.5

        net_infra = infra_score + excl_penalty
        net_agent = agent_score + excl_penalty

        # Must clearly belong to at least one of the 2 core domains
        if max(net_infra, net_agent) < min_domain_score:
            continue

        if net_infra >= min_domain_score and net_agent >= min_domain_score:
            overlap_count += 1

        primary_domain = "ai_infra" if net_infra >= net_agent else "agent_eng"
        total_score = max(net_infra, net_agent) + 0.25 * min(max(0.0, net_infra), max(0.0, net_agent)) + bonus

        enriched_item = dict(item)
        enriched_item["primary_domain"] = primary_domain
        enriched_item["infra_score"] = round(net_infra, 2)
        enriched_item["agent_score"] = round(net_agent, 2)
        enriched_item["total_score"] = round(total_score, 2)
        enriched_item["matched_keywords"] = sorted(set(t_infra_hits + a_infra_hits + t_agent_hits + a_agent_hits))[:10]
        enriched_item["penalty_keywords"] = sorted(set(t_excl_hits + a_excl_hits))[:6]

        if primary_domain == "ai_infra":
            ai_infra_pool.append(enriched_item)
        else:
            agent_eng_pool.append(enriched_item)

    ai_infra_pool.sort(key=lambda x: x["total_score"], reverse=True)
    agent_eng_pool.sort(key=lambda x: x["total_score"], reverse=True)

    infra_quota = int(round(max_candidates * infra_share))
    agent_quota = max_candidates - infra_quota

    selected_infra = ai_infra_pool[:infra_quota]
    selected_agent = agent_eng_pool[:agent_quota]

    # Backfill if one bucket has fewer than its quota
    shortfall_infra = infra_quota - len(selected_infra)
    shortfall_agent = agent_quota - len(selected_agent)
    if shortfall_infra > 0:
        selected_agent = agent_eng_pool[: agent_quota + shortfall_infra]
    elif shortfall_agent > 0:
        selected_infra = ai_infra_pool[: infra_quota + shortfall_agent]

    shortlist = selected_infra + selected_agent
    shortlist.sort(key=lambda x: x["total_score"], reverse=True)

    stats = {
        "total_fetched": len(raw_items),
        "dedup_excluded": dedup_excluded,
        "ai_infra_matched": len(ai_infra_pool),
        "agent_eng_matched": len(agent_eng_pool),
        "cross_domain_overlap": overlap_count,
        "shortlist_total": len(shortlist),
        "shortlist_ai_infra": len(selected_infra),
        "shortlist_agent_eng": len(selected_agent),
    }
    print(
        f"[prefilter] fetched={stats['total_fetched']} dedup_skipped={dedup_excluded} "
        f"matched(ai_infra={stats['ai_infra_matched']}, agent_eng={stats['agent_eng_matched']}, "
        f"overlap={overlap_count}) -> shortlist={len(shortlist)} "
        f"(infra={len(selected_infra)}, agent={len(selected_agent)})"
    )
    return shortlist, stats
