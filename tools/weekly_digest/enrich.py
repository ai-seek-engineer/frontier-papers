"""Full-text HTML extraction (arXiv HTML / engineering blogs) & GitHub metadata enrichment."""

from __future__ import annotations

import concurrent.futures
import json
import re
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

USER_AGENT = "frontier-papers-weekly-digest/1.0 (+https://github.com/ai-seek-engineer/frontier-papers)"
GITHUB_REPO_RE = re.compile(r"https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")

PRIORITY_SECTION_HINTS = (
    "abstract",
    "introduction",
    "overview",
    "system",
    "architecture",
    "design",
    "method",
    "approach",
    "implementation",
    "evaluation",
    "experiment",
    "result",
    "benchmark",
    "ablation",
    "limitation",
    "discussion",
    "conclusion",
)
SKIP_SECTION_HINTS = (
    "references",
    "bibliography",
    "acknowledgment",
    "acknowledgement",
    "appendix",
    "ethics statement",
    "broader impact",
)


class _StructuredHTMLTextExtractor(HTMLParser):
    """Extract clean section-segmented plain text from arXiv HTML or blog HTML."""

    SKIP_TAGS = {"script", "style", "noscript", "nav", "footer", "svg", "annotation", "annotation-xml"}
    HEADING_TAGS = {"h1", "h2", "h3", "h4"}
    BLOCK_TAGS = {"p", "div", "li", "tr", "section", "article", "pre", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_heading = False
        self._heading_buf: list[str] = []
        self._current_title = "Preamble"
        self._current_chunks: list[str] = []
        self.sections: list[tuple[str, str]] = []

    def _flush_section(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._current_chunks)).strip()
        if text:
            self.sections.append((self._current_title, text))
        self._current_chunks = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in self.HEADING_TAGS:
            self._flush_section()
            self._in_heading = True
            self._heading_buf = []
        elif t in self.BLOCK_TAGS:
            self._current_chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t in self.HEADING_TAGS and self._in_heading:
            self._in_heading = False
            heading = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            if heading:
                self._current_title = heading[:120]
            self._heading_buf = []
        elif t in self.BLOCK_TAGS:
            self._current_chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_heading:
            self._heading_buf.append(data)
        else:
            self._current_chunks.append(data)

    def finalize(self) -> list[tuple[str, str]]:
        self._flush_section()
        return self.sections


def _fetch_url_text(url: str, timeout: int = 20) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if "pdf" in ctype.lower() or "octet-stream" in ctype.lower():
                return None
            raw = resp.read(2_500_000)  # cap at 2.5 MB
            return raw.decode("utf-8", errors="ignore")
    except Exception:
        return None


def _select_high_signal_sections(sections: list[tuple[str, str]], max_chars: int) -> str:
    """Prioritize Intro, System/Method, Experiments/Evaluation, and Conclusion within budget."""
    kept: list[tuple[str, str]] = []
    for title, body in sections:
        low = title.lower()
        if any(bad in low for bad in SKIP_SECTION_HINTS):
            continue
        if len(body) < 80:
            continue
        kept.append((title, body))

    if not kept:
        return ""

    # Prioritize key engineering/evaluation sections, while keeping reading order
    prioritized: list[tuple[str, str]] = []
    secondary: list[tuple[str, str]] = []
    for title, body in kept:
        low = title.lower()
        if any(h in low for h in PRIORITY_SECTION_HINTS):
            prioritized.append((title, body))
        else:
            secondary.append((title, body))

    chosen = prioritized if sum(len(b) for _, b in prioritized) >= max_chars * 0.4 else kept
    if len(chosen) < 3 and secondary:
        chosen = chosen + secondary[:3]

    out_parts: list[str] = []
    used = 0
    per_sec_cap = max(1200, max_chars // max(1, min(len(chosen), 6)))
    for title, body in chosen:
        if used >= max_chars:
            break
        remaining = max_chars - used
        snippet = body[: min(per_sec_cap, remaining)]
        block = f"### {title}\n{snippet}\n"
        out_parts.append(block)
        used += len(block)
    return "\n".join(out_parts).strip()


def _fetch_github_info(github_urls: list[str], timeout: int = 6) -> list[dict[str, Any]]:
    infos: list[dict[str, Any]] = []
    seen: set[str] = set()
    for url in github_urls[:2]:
        m = GITHUB_REPO_RE.match(url)
        if not m:
            continue
        owner, repo = m.group(1), m.group(2)
        key = f"{owner}/{repo}".lower()
        if key in seen:
            continue
        seen.add(key)
        api_url = f"https://api.github.com/repos/{owner}/{repo}"
        req = urllib.request.Request(
            api_url,
            headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                infos.append(
                    {
                        "repo": f"{owner}/{repo}",
                        "url": data.get("html_url", url),
                        "stars": int(data.get("stargazers_count") or 0),
                        "description": (data.get("description") or "")[:200],
                    }
                )
        except Exception:
            infos.append({"repo": f"{owner}/{repo}", "url": url, "stars": None, "description": ""})
    return infos


def _enrich_one(item: dict[str, Any], max_chars: int, fetch_gh: bool, timeout: int) -> dict[str, Any]:
    rec = dict(item)
    extracted_text = ""
    fulltext_source = "abstract_only"

    urls_to_try: list[str] = []
    if rec.get("source") == "blog":
        urls_to_try.append(rec["url"])
    else:
        if rec.get("html_url"):
            urls_to_try.append(rec["html_url"])
        fallback_html = f"https://arxiv.org/html/{rec['id']}"
        if fallback_html not in urls_to_try:
            urls_to_try.append(fallback_html)

    for url in urls_to_try:
        html = _fetch_url_text(url, timeout=timeout)
        if not html or "HTML is not available" in html or len(html) < 1500:
            continue
        parser = _StructuredHTMLTextExtractor()
        try:
            parser.feed(html)
            sections = parser.finalize()
            extracted_text = _select_high_signal_sections(sections, max_chars=max_chars)
            if len(extracted_text) >= 400:
                fulltext_source = "arxiv_html" if rec.get("source") != "blog" else "blog_html"
                break
        except Exception:
            continue

    rec["fulltext_source"] = fulltext_source
    rec["extracted_text"] = extracted_text
    if fetch_gh and rec.get("github_urls"):
        rec["github_meta"] = _fetch_github_info(rec["github_urls"])
    else:
        rec["github_meta"] = []
    return rec


def enrich_top_candidates(
    top_items: list[dict[str, Any]],
    dossiers_dir: Path,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Fetch HTML full text + GitHub stats for Top K papers and persist per-paper dossier files."""
    dossiers_dir.mkdir(parents=True, exist_ok=True)
    enrich_cfg = cfg["enrich"]
    max_chars = int(enrich_cfg.get("max_chars_per_paper", 9000))
    fetch_gh = bool(enrich_cfg.get("fetch_github_stars", True))
    timeout = int(enrich_cfg.get("http_timeout_seconds", 20))

    enriched: list[dict[str, Any]] = [None] * len(top_items)  # type: ignore[list-item]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        fut_to_idx = {
            pool.submit(_enrich_one, item, max_chars, fetch_gh, timeout): idx
            for idx, item in enumerate(top_items)
        }
        for fut in concurrent.futures.as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            try:
                enriched[idx] = fut.result()
            except Exception as exc:
                fallback = dict(top_items[idx])
                fallback["fulltext_source"] = f"error:{exc}"
                fallback["extracted_text"] = ""
                fallback["github_meta"] = []
                enriched[idx] = fallback

    html_hits = 0
    for idx, rec in enumerate(enriched, start=1):
        if rec["fulltext_source"].endswith("_html"):
            html_hits += 1
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", rec["id"])
        dossier_path = dossiers_dir / f"{idx:02d}_{safe_id}.md"
        gh_lines = ""
        if rec.get("github_meta"):
            gh_lines = "\n".join(
                f"- {g['url']} (stars: {g['stars'] if g['stars'] is not None else 'N/A'}) {g['description']}"
                for g in rec["github_meta"]
            )
        elif rec.get("github_urls"):
            gh_lines = "\n".join(f"- {u}" for u in rec["github_urls"])

        dossier_md = (
            f"# {rec['title']}\n\n"
            f"- ID: `{rec['id']}`\n"
            f"- URL: {rec['url']}\n"
            f"- Published: {rec['published_date']} ({rec.get('window_tag', 'in_window')})\n"
            f"- Source: {rec.get('source', 'arxiv')} | Categories: {', '.join(rec.get('categories') or [])}\n"
            f"- Domain Hint: {rec.get('triage_domain') or rec.get('primary_domain')}\n"
            f"- HF Upvotes: {rec.get('hf_upvotes', 0)} | Org: {rec.get('hf_org') or 'N/A'}\n"
            f"- Comment: {rec.get('comment') or 'N/A'}\n"
            f"- Fulltext Source: {rec['fulltext_source']}\n"
            + (f"- GitHub:\n{gh_lines}\n" if gh_lines else "- GitHub: None found\n")
            + f"\n## Abstract\n{rec.get('abstract', '')}\n"
            + (f"\n## HF AI Summary\n{rec['hf_ai_summary']}\n" if rec.get("hf_ai_summary") else "")
            + (
                f"\n## Extracted Full-Text Key Sections\n{rec['extracted_text']}\n"
                if rec.get("extracted_text")
                else "\n## Extracted Full-Text Key Sections\n(Full HTML unavailable; rely strictly on Abstract & metadata above without inventing metrics.)\n"
            )
        )
        dossier_path.write_text(dossier_md, encoding="utf-8")
        rec["dossier_path"] = str(dossier_path)

    print(f"[enrich] Enriched {len(enriched)} items ({html_hits}/{len(enriched)} with full HTML text)")
    return enriched
