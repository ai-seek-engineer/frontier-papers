"""Deterministic validation gate & Hugo build smoke check for generated Weekly Markdown."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from store import ARXIV_ID_RE, normalize_arxiv_id

ANSI_RE = re.compile(r"\x1b\[[0-9;?<>]*[ -/]*[@-~]")
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
MD_LINK_RE = re.compile(r"\[[^\]]+\]\((https?://[^)\s]+)\)")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

REQUIRED_H2_PREFIXES = [
    "## 1.",
    "## 2.",
    "## 3.",
    "## 4.",
    "## 5.",
]


def sanitize_markdown(text: str) -> str:
    """Strip accidental outer code fences and trailing whitespace."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned + "\n"


def validate_markdown(
    text: str,
    allowed_items: list[dict[str, Any]],
    past_covered_ids: dict[str, str],
) -> tuple[list[str], dict[str, Any]]:
    """Return (errors, report_metrics). Empty error list means PASS."""
    errors: list[str] = []
    lines = text.splitlines()

    if len(text) < 1800:
        errors.append(f"内容过短（仅 {len(text)} 字符，要求 >= 1800 字符）")

    if not lines:
        return ["文档为空"], {}

    first_line = lines[0].strip()
    if first_line == "---" or first_line == "+++":
        errors.append("检测到 YAML/TOML Frontmatter（严禁包含 Frontmatter）")
    elif first_line != "# Weekly AI Paper Digest":
        errors.append(f"第一行必须是 `# Weekly AI Paper Digest`，实际为：{first_line[:100]!r}")

    if ANSI_RE.search(text):
        errors.append("检测到终端 ANSI 控制字符残留")

    emoji_hits = EMOJI_RE.findall(text)
    if emoji_hits:
        errors.append(f"检测到禁止使用的 Emoji：{''.join(sorted(set(emoji_hits))[:10])}")

    in_code_block = False
    bold_heading_lines: list[int] = []
    blockquote_lines: list[int] = []
    h2_positions: list[tuple[int, str]] = []

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        if re.match(r"^\*\*#+", stripped):
            bold_heading_lines.append(idx)
        if re.match(r"^>\s*", stripped):
            blockquote_lines.append(idx)
        if stripped.startswith("## "):
            h2_positions.append((idx, stripped))

    if bold_heading_lines:
        errors.append(f"检测到非法粗体包裹标题（`**#`），行号：{bold_heading_lines[:5]}")
    if blockquote_lines:
        errors.append(f"检测到禁止使用的 Markdown 引用块（`>`），行号：{blockquote_lines[:5]}")

    # Check all 5 required H2 sections appear in order
    last_pos = -1
    for prefix in REQUIRED_H2_PREFIXES:
        matched = [pos for pos, heading in h2_positions if heading.startswith(prefix)]
        if not matched:
            errors.append(f"缺少必需二级标题：`{prefix}`")
        elif matched[0] <= last_pos:
            errors.append(f"二级标题顺序错误：`{prefix}` 出现在前一节之前")
        else:
            last_pos = matched[0]

    # Check CJK ratio on prose (strip URLs & markdown punctuation)
    prose = re.sub(r"https?://\S+", "", text)
    prose = re.sub(r"`[^`]+`", "", prose)
    prose_alnum = re.findall(r"[\u4e00-\u9fffA-Za-z]", prose)
    cjk_chars = CJK_RE.findall(prose)
    cjk_ratio = (len(cjk_chars) / len(prose_alnum)) if prose_alnum else 0.0
    if cjk_ratio < 0.40:
        errors.append(f"中文占比过低（{cjk_ratio:.1%} < 40%），疑似发生英文语言漂移")

    # Anti-hallucination citation check
    allowed_arxiv_ids: set[str] = set()
    allowed_urls: set[str] = set()
    for item in allowed_items:
        iid = str(item.get("id", ""))
        if not iid.startswith("blog:"):
            nid = normalize_arxiv_id(iid)
            if nid:
                allowed_arxiv_ids.add(nid)
                allowed_urls.add(f"https://arxiv.org/abs/{nid}")
                allowed_urls.add(f"http://arxiv.org/abs/{nid}")
                allowed_urls.add(f"https://arxiv.org/pdf/{nid}")
                allowed_urls.add(f"https://arxiv.org/html/{nid}")
        if item.get("url"):
            allowed_urls.add(str(item["url"]).rstrip("/"))
        for gh in item.get("github_urls") or []:
            allowed_urls.add(str(gh).rstrip("/"))
        if item.get("code_url"):
            allowed_urls.add(str(item["code_url"]).rstrip("/"))
        # Also allow URLs that appear verbatim in the fetched full-text dossier
        for body_url in re.findall(r"https?://[^\s<>)\"']+", item.get("extracted_text") or ""):
            allowed_urls.add(body_url.rstrip(".,;:)]}'\"/"))

    cited_arxiv_ids = sorted(set(ARXIV_ID_RE.findall(text)))
    cited_urls = sorted(set(u.rstrip("/") for u in MD_LINK_RE.findall(text)))

    unknown_arxiv = [aid for aid in cited_arxiv_ids if aid not in allowed_arxiv_ids]
    if unknown_arxiv:
        errors.append(
            f"检测到未在候选池中的 arXiv ID（疑似幻觉或越界引用）：{unknown_arxiv}"
        )

    repeated_arxiv = [aid for aid in cited_arxiv_ids if aid in past_covered_ids]
    if repeated_arxiv:
        errors.append(
            f"检测到与近 8 周历史周报重复的 arXiv ID：{[(aid, past_covered_ids[aid]) for aid in repeated_arxiv]}"
        )

    unknown_urls: list[str] = []
    for u in cited_urls:
        # Allow any arXiv URL whose normalized ID is allowed
        m_ax = re.match(r"^https?://arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$", u)
        if m_ax:
            if m_ax.group(1) not in allowed_arxiv_ids:
                unknown_urls.append(u)
            continue
        if u not in allowed_urls:
            unknown_urls.append(u)
    if unknown_urls:
        errors.append(f"检测到候选池之外的链接：{unknown_urls[:5]}")

    distinct_cited_count = len(set(cited_arxiv_ids) | {u for u in cited_urls if "arxiv.org" not in u})
    if distinct_cited_count < 6:
        errors.append(f"有效引用论文/文章数过少（仅 {distinct_cited_count} 篇，至少应覆盖 6 篇）")

    # Verify clickable links count
    if len(cited_urls) < 6:
        errors.append(f"可点击 Markdown 链接数量不足（仅 {len(cited_urls)} 个，至少应有 6 个）")

    metrics = {
        "chars": len(text),
        "lines": len(lines),
        "cjk_ratio": round(cjk_ratio, 3),
        "cited_arxiv_count": len(cited_arxiv_ids),
        "cited_urls_count": len(cited_urls),
        "cited_arxiv_ids": cited_arxiv_ids,
    }
    return errors, metrics


def run_hugo_build_check(repo_root: Path, week_date: str) -> list[str]:
    """Run scripts/hugo-with-math.sh into a temporary output directory and verify generated HTML."""
    script_path = repo_root / "scripts" / "hugo-with-math.sh"
    if not script_path.exists():
        return [f"Missing Hugo build script: {script_path}"]

    with tempfile.TemporaryDirectory(prefix="hugo-weekly-check-") as tmp_dir:
        cmd = ["bash", str(script_path), "--minify", "-d", tmp_dir]
        proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return [f"Hugo 构建失败 (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"]

        expected_html = Path(tmp_dir) / "weekly" / week_date / "index.html"
        if not expected_html.exists():
            return [f"Hugo 构建完成但未生成目标页面：{expected_html}"]

    return []
