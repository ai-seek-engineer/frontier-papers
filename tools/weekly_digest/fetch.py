"""Multi-source deterministic fetcher: arXiv API, Hugging Face Daily Papers, and RSS blogs."""

from __future__ import annotations

import datetime as dt
import email.utils
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from store import normalize_arxiv_id

USER_AGENT = "frontier-papers-weekly-digest/1.0 (+https://github.com/ai-seek-engineer/frontier-papers)"
ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
GITHUB_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def _http_get(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 404):
                raise
            wait = 2.0 * (attempt + 1)
            time.sleep(wait)
    assert last_err is not None
    raise last_err


def _clean_whitespace(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _extract_github_urls(*texts: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for t in texts:
        for match in GITHUB_RE.findall(t or ""):
            cleaned = match.rstrip(".,;:)]}'\"")
            if cleaned.endswith(".git"):
                cleaned = cleaned[:-4]
            if cleaned not in seen:
                seen.add(cleaned)
                found.append(cleaned)
    return found


def fetch_arxiv(
    categories: list[str],
    fetch_start: dt.date,
    window_start: dt.date,
    window_end: dt.date,
    max_per_category: int = 350,
    page_size: int = 100,
    delay_seconds: float = 3.0,
) -> dict[str, dict[str, Any]]:
    """Fetch arXiv submissions across categories within [fetch_start, window_end] via submittedDate range."""
    papers: dict[str, dict[str, Any]] = {}
    first_request = True
    date_from = fetch_start.strftime("%Y%m%d") + "0000"
    date_to = window_end.strftime("%Y%m%d") + "2359"

    for cat in categories:
        start_idx = 0
        cat_count = 0
        reached_cutoff = False

        while start_idx < max_per_category and not reached_cutoff:
            if not first_request:
                time.sleep(delay_seconds)
            first_request = False

            params = urllib.parse.urlencode(
                {
                    "search_query": f"cat:{cat} AND submittedDate:[{date_from} TO {date_to}]",
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                    "start": start_idx,
                    "max_results": min(page_size, max_per_category - start_idx),
                }
            )
            url = f"https://export.arxiv.org/api/query?{params}"
            try:
                raw = _http_get(url, timeout=45, retries=3)
            except Exception as exc:
                print(f"[fetch][warn] arXiv query failed for {cat} start={start_idx}: {exc}")
                break

            root = ET.fromstring(raw)
            entries = root.findall("atom:entry", ATOM_NS)
            if not entries:
                break

            for entry in entries:
                raw_id_url = _clean_whitespace(entry.findtext("atom:id", default="", namespaces=ATOM_NS))
                raw_id = raw_id_url.rsplit("/", 1)[-1]
                arxiv_id = normalize_arxiv_id(raw_id)
                if not arxiv_id:
                    continue

                pub_str = _clean_whitespace(entry.findtext("atom:published", default="", namespaces=ATOM_NS))
                upd_str = _clean_whitespace(entry.findtext("atom:updated", default="", namespaces=ATOM_NS))
                if not pub_str:
                    continue
                pub_date = dt.date.fromisoformat(pub_str[:10])
                upd_date = dt.date.fromisoformat(upd_str[:10]) if upd_str else pub_date

                if pub_date < fetch_start:
                    reached_cutoff = True
                    continue
                if pub_date > window_end:
                    continue

                title = _clean_whitespace(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
                abstract = _clean_whitespace(entry.findtext("atom:summary", default="", namespaces=ATOM_NS))
                comment = _clean_whitespace(entry.findtext("arxiv:comment", default="", namespaces=ATOM_NS))
                authors = [
                    _clean_whitespace(a.findtext("atom:name", default="", namespaces=ATOM_NS))
                    for a in entry.findall("atom:author", ATOM_NS)
                ]
                entry_cats = [
                    c.attrib.get("term", "")
                    for c in entry.findall("atom:category", ATOM_NS)
                    if c.attrib.get("term")
                ]

                if arxiv_id in papers:
                    existing_cats = set(papers[arxiv_id]["categories"])
                    existing_cats.update(entry_cats)
                    existing_cats.add(cat)
                    papers[arxiv_id]["categories"] = sorted(existing_cats)
                    continue

                github_urls = _extract_github_urls(abstract, comment)
                papers[arxiv_id] = {
                    "id": arxiv_id,
                    "raw_id": raw_id,
                    "source": "arxiv",
                    "title": title,
                    "abstract": abstract,
                    "comment": comment,
                    "authors": authors[:8],
                    "published_date": pub_date.isoformat(),
                    "updated_date": upd_date.isoformat(),
                    "window_tag": "in_window" if pub_date >= window_start else "boundary",
                    "categories": sorted(set(entry_cats) | {cat}),
                    "url": f"https://arxiv.org/abs/{arxiv_id}",
                    "html_url": f"https://arxiv.org/html/{raw_id}",
                    "github_urls": github_urls,
                    "hf_upvotes": 0,
                    "hf_ai_summary": "",
                    "hf_org": "",
                }
                cat_count += 1

            if len(entries) < page_size:
                break
            start_idx += len(entries)

        print(f"[fetch] arXiv {cat}: +{cat_count} new unique papers (total={len(papers)})")

    return papers


def fetch_hf_daily_papers(
    papers: dict[str, dict[str, Any]],
    fetch_start: dt.date,
    window_start: dt.date,
    window_end: dt.date,
) -> int:
    """Enrich arXiv pool with Hugging Face Daily Papers upvotes, repos, and any missed papers."""
    added_or_enriched = 0
    cur = fetch_start
    while cur <= window_end:
        url = f"https://huggingface.co/api/daily_papers?date={cur.isoformat()}"
        try:
            raw = _http_get(url, timeout=20, retries=2)
            items = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            print(f"[fetch][warn] HF Daily Papers failed for {cur}: {exc}")
            cur += dt.timedelta(days=1)
            continue

        if not isinstance(items, list):
            cur += dt.timedelta(days=1)
            continue

        for item in items:
            p = item.get("paper") or {}
            aid = normalize_arxiv_id(str(p.get("id") or ""))
            if not aid:
                continue
            upvotes = int(p.get("upvotes") or 0)
            gh_repo = (p.get("githubRepo") or "").strip()
            ai_summary = _clean_whitespace(p.get("ai_summary") or item.get("summary") or "")
            org = ((p.get("organization") or {}).get("fullname") or (p.get("organization") or {}).get("name") or "").strip()

            if aid in papers:
                rec = papers[aid]
                rec["hf_upvotes"] = max(rec.get("hf_upvotes", 0), upvotes)
                if ai_summary and not rec.get("hf_ai_summary"):
                    rec["hf_ai_summary"] = ai_summary
                if org and not rec.get("hf_org"):
                    rec["hf_org"] = org
                if gh_repo and gh_repo not in rec["github_urls"]:
                    rec["github_urls"].append(gh_repo)
                added_or_enriched += 1
            else:
                pub_str = str(p.get("publishedAt") or cur.isoformat())[:10]
                try:
                    pub_date = dt.date.fromisoformat(pub_str)
                except ValueError:
                    pub_date = cur
                if pub_date < fetch_start or pub_date > window_end:
                    continue
                title = _clean_whitespace(p.get("title") or item.get("title") or "")
                abstract = _clean_whitespace(p.get("summary") or item.get("summary") or "")
                github_urls = _extract_github_urls(abstract, gh_repo)
                if gh_repo and gh_repo not in github_urls:
                    github_urls.append(gh_repo)
                papers[aid] = {
                    "id": aid,
                    "raw_id": aid,
                    "source": "arxiv+hf",
                    "title": title,
                    "abstract": abstract,
                    "comment": "",
                    "authors": [
                        _clean_whitespace(a.get("name"))
                        for a in (p.get("authors") or [])[:8]
                        if isinstance(a, dict) and a.get("name")
                    ],
                    "published_date": pub_date.isoformat(),
                    "updated_date": pub_date.isoformat(),
                    "window_tag": "in_window" if pub_date >= window_start else "boundary",
                    "categories": ["hf.daily"],
                    "url": f"https://arxiv.org/abs/{aid}",
                    "html_url": f"https://arxiv.org/html/{aid}",
                    "github_urls": github_urls,
                    "hf_upvotes": upvotes,
                    "hf_ai_summary": ai_summary,
                    "hf_org": org,
                }
                added_or_enriched += 1

        cur += dt.timedelta(days=1)

    print(f"[fetch] HF Daily Papers enriched/added: {added_or_enriched}")
    return added_or_enriched


def _parse_feed_date(raw_date: str) -> dt.date | None:
    raw_date = raw_date.strip()
    if not raw_date:
        return None
    if re.match(r"^\d{4}-\d{2}-\d{2}", raw_date):
        try:
            return dt.date.fromisoformat(raw_date[:10])
        except ValueError:
            pass
    try:
        parsed = email.utils.parsedate_to_datetime(raw_date)
        return parsed.date()
    except Exception:
        return None


def fetch_rss_blogs(
    feeds: list[dict[str, str]],
    fetch_start: dt.date,
    window_start: dt.date,
    window_end: dt.date,
) -> list[dict[str, Any]]:
    """Fetch recent posts from curated AI Infra / Agent engineering blogs."""
    posts: list[dict[str, Any]] = []
    for feed in feeds:
        name = feed["name"]
        url = feed["url"]
        domain_hint = feed.get("domain_hint", "mixed")
        try:
            raw = _http_get(url, timeout=15, retries=2)
            root = ET.fromstring(raw)
        except Exception as exc:
            print(f"[fetch][warn] RSS feed skipped ({name}): {exc}")
            continue

        # Support RSS 2.0 (<item>) and Atom (<entry>)
        items = root.findall(".//item")
        is_atom = False
        if not items:
            items = root.findall("atom:entry", ATOM_NS) or root.findall(".//{http://www.w3.org/2005/Atom}entry")
            is_atom = True

        count = 0
        for item in items:
            if is_atom:
                title = _clean_whitespace(item.findtext("{http://www.w3.org/2005/Atom}title"))
                link_el = item.find("{http://www.w3.org/2005/Atom}link")
                link = (link_el.attrib.get("href", "") if link_el is not None else "").strip()
                pub_raw = (
                    item.findtext("{http://www.w3.org/2005/Atom}published")
                    or item.findtext("{http://www.w3.org/2005/Atom}updated")
                    or ""
                )
                summary = _clean_whitespace(
                    re.sub(
                        r"<[^>]+>",
                        " ",
                        item.findtext("{http://www.w3.org/2005/Atom}summary")
                        or item.findtext("{http://www.w3.org/2005/Atom}content")
                        or "",
                    )
                )
            else:
                title = _clean_whitespace(item.findtext("title"))
                link = _clean_whitespace(item.findtext("link"))
                pub_raw = item.findtext("pubDate") or item.findtext("{http://purl.org/dc/elements/1.1/}date") or ""
                summary = _clean_whitespace(re.sub(r"<[^>]+>", " ", item.findtext("description") or ""))

            pub_date = _parse_feed_date(pub_raw)
            if not pub_date or pub_date < fetch_start or pub_date > window_end or not link:
                continue

            slug = re.sub(r"[^a-zA-Z0-9]+", "-", f"{name}-{pub_date.isoformat()}-{title[:32]}").strip("-").lower()
            posts.append(
                {
                    "id": f"blog:{slug}",
                    "raw_id": f"blog:{slug}",
                    "source": "blog",
                    "blog_name": name,
                    "domain_hint": domain_hint,
                    "title": title,
                    "abstract": summary[:1500],
                    "comment": f"Engineering blog post from {name}",
                    "authors": [name],
                    "published_date": pub_date.isoformat(),
                    "updated_date": pub_date.isoformat(),
                    "window_tag": "in_window" if pub_date >= window_start else "boundary",
                    "categories": ["blog"],
                    "url": link,
                    "html_url": link,
                    "github_urls": _extract_github_urls(summary),
                    "hf_upvotes": 0,
                    "hf_ai_summary": "",
                    "hf_org": name,
                }
            )
            count += 1

        print(f"[fetch] RSS {name}: +{count} posts in window")
    return posts
