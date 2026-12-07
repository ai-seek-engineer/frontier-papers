"""Prompt templates and JSON schemas for the streamlined AI Infra + Agent Engineering Weekly Digest."""

from __future__ import annotations

import json
from typing import Any

TRIAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "selected": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "domain": {"type": "string", "enum": ["ai_infra", "agent_eng"]},
                    "priority_score": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "domain", "priority_score", "reason"],
            },
        }
    },
    "required": ["selected"],
}

READER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "title": {"type": "string"},
        "url": {"type": "string"},
        "published_date": {"type": "string"},
        "domain": {"type": "string", "enum": ["ai_infra", "agent_eng", "skip"]},
        "subtopic": {"type": "string"},
        "org_or_stack": {"type": "string"},
        "has_code": {"type": "boolean"},
        "code_url": {"type": "string"},
        "one_liner_zh": {"type": "string"},
        "verified_contributions_zh": {
            "type": "array",
            "items": {"type": "string"},
        },
        "verified_metrics": {
            "type": "array",
            "items": {"type": "string"},
        },
        "engineering_rating": {"type": "string", "enum": ["极高", "高", "中高", "中", "低"]},
        "engineering_analysis_zh": {"type": "string"},
        "caveats_or_hype_check_zh": {"type": "string"},
        "deep_read_verdict_zh": {"type": "string"},
        "is_diagnostic_or_negative_result": {"type": "boolean"},
        "rank_score": {"type": "number"},
    },
    "required": [
        "id",
        "title",
        "url",
        "published_date",
        "domain",
        "subtopic",
        "org_or_stack",
        "has_code",
        "code_url",
        "one_liner_zh",
        "verified_contributions_zh",
        "verified_metrics",
        "engineering_rating",
        "engineering_analysis_zh",
        "caveats_or_hype_check_zh",
        "deep_read_verdict_zh",
        "is_diagnostic_or_negative_result",
        "rank_score",
    ],
}

BATCH_READER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "papers": {
            "type": "array",
            "items": READER_SCHEMA,
        }
    },
    "required": ["papers"],
}


def build_triage_prompt(candidates: list[dict[str, Any]], top_k: int, start_date: str, end_date: str) -> str:
    compact_lines = []
    for c in candidates:
        gh = c["github_urls"][0] if c.get("github_urls") else ""
        compact_lines.append(
            f"- ID: {c['id']} | Date: {c['published_date']} ({c.get('window_tag')}) | "
            f"Hint: {c['primary_domain']} | HF_upvotes: {c.get('hf_upvotes', 0)} | "
            f"Code: {'yes' if gh else 'no'}\n"
            f"  Title: {c['title']}\n"
            f"  Abstract: {c['abstract'][:520]}"
        )
    cand_block = "\n".join(compact_lines)
    return f"""你是资深 AI Infra 与 Agent 系统架构师。请从以下 {len(candidates)} 篇候选论文/工程文章（窗口 {start_date} ~ {end_date}）中，精准筛选出最值得精读的 Top {top_k} 篇，返回严格符合 JSON Schema 的结果。

【仅保留 2 大核心领域】
1. `ai_infra`（AI Infra & 推理/服务系统）：
   - LLM 推理优化与 Serving 引擎（KV Cache、Speculative Decoding、MoE Serving、PD 分离、调度/Batching、GPU Kernel、低比特量化、显存/带宽/能耗/TCO）
   - 分布式训练与服务基础设施（vLLM/SGLang/TensorRT-LLM/Ray、集合通信、容错、大规模集群调度、长程 Agent Rollout 基础设施）
2. `agent_eng`（Agent 工程与运行时）：
   - Agent Runtime / Harness / Loop 工程、长程上下文压缩与记忆管理、Tool Calling / MCP / Sandbox / 缓存优化
   - Coding / Computer-Use / CLI Agent 工程落地、Agent 安全/状态约束/可审计基础设施、用 Agent 自动优化系统或 GPU Kernel

【严格剔除】
- 传统 SFT / 静态对齐 / RLHF / DPO 偏好公式微调；
- 纯理论证明、纯 CV/音视频/生物医疗/机器人硬件；
- 无吞吐/延迟/成本/成功率工程指标的泛泛多 Agent 编排套壳或纯辩论框架；
- 无新工程价值的旧会议论文归档。

【筛选要求】
- 总计选出恰好 {top_k} 篇（若高价值不足可略少，不少于 10 篇），`ai_infra` 与 `agent_eng` 尽量均衡（约 7–9 篇 `ai_infra` + 6–8 篇 `agent_eng`）。
- 优先选择：有真实系统/硬件指标、有开源代码或主流生产栈集成、或者高质量诊断/反证（能帮工程师避坑）的工作。
- `id` 必须严格逐字复制下方候选列表中的 ID，禁止修改或编造。

【候选列表】
{cand_block}
"""


def build_reader_prompt(item_meta: dict[str, Any], dossier_text: str) -> str:
    return f"""你是一位严苛的 Staff AI Systems / Agent 工程师。请精读下面这篇论文/文章的完整档案，提取可核验的工程事实并输出严格 JSON。

【硬性纪律】
1. 只能提取材料中**明确给出**的数据与机制，严禁脑补或编造任何指标、硬件型号、开源链接或作者机构。若材料未给出具体数字，请在 `verified_metrics` 留空数组并说明定性结论。
2. 明确判断这篇文章是 `ai_infra`、`agent_eng`，还是工程含金量过低/跑题应标为 `skip`（例如纯 SFT/RLHF 理论或空洞多 Agent 套壳）。
3. `caveats_or_hype_check_zh` 必须站在生产落地视角挑刺：前提假设是什么？有没有 benchmark 水分？是否只适合特定 workload？
4. `id` 必须精确输出 `{item_meta['id']}`，`url` 必须精确输出 `{item_meta['url']}`，`published_date` 必须精确输出 `{item_meta['published_date']}`。
5. `rank_score` 为 0–10 分（工程落地 ROI + 行业信号强度；9+ 表示本周必读级，7.5–8.9 表示高价值，6–7.4 表示可备案，<6 表示跳过）。

【论文/文章档案】
{dossier_text}
"""


def build_batch_reader_prompt(batch_entries: list[tuple[dict[str, Any], str]]) -> str:
    """Build a grouped prompt for reading N (e.g., 5) papers in a single fast agent turn."""
    sections = []
    manifest_lines = []
    for idx, (meta, dossier_text) in enumerate(batch_entries, start=1):
        manifest_lines.append(
            f"{idx}. id=`{meta['id']}` | url=`{meta['url']}` | published_date=`{meta['published_date']}` | title={meta['title']}"
        )
        sections.append(
            f"================ PAPER {idx}/{len(batch_entries)} ================\n"
            f"{dossier_text.strip()}\n"
        )
    manifest_block = "\n".join(manifest_lines)
    papers_block = "\n\n".join(sections)

    return f"""你是一位严苛的 Staff AI Systems / Agent 工程师。请逐篇精读下方共 {len(batch_entries)} 篇论文/文章的完整档案，为每一篇提取可核验的工程事实，并按给定 JSON Schema 在 `papers` 数组中返回恰好 {len(batch_entries)} 条记录（顺序与下方一致）。

【硬性纪律】
1. 只能提取每篇材料中**明确给出**的数据与机制，严禁跨论文混淆数据，严禁脑补或编造任何指标、硬件型号、开源链接或作者机构。若材料未给出具体数字，请在 `verified_metrics` 留空数组并说明定性结论。
2. 逐篇判断归属：`ai_infra`、`agent_eng`，或工程含金量过低/跑题标为 `skip`（如纯 SFT/RLHF 理论或空洞多 Agent 套壳）。
3. 每篇的 `caveats_or_hype_check_zh` 必须站在生产落地视角挑刺：前提假设、benchmark 水分、适用 workload 边界。
4. 每篇的 `id`、`url`、`published_date` 必须严格逐字复制下方清单，不得改动：
{manifest_block}
5. `rank_score` 为 0–10 分（工程落地 ROI + 行业信号强度；9+ 本周必读，7.5–8.9 高价值，6–7.4 可备案，<6 跳过）。

【本批次 {len(batch_entries)} 篇论文/文章档案】
{papers_block}
"""


def build_synthesizer_prompt_template(
    start_date: str,
    end_date: str,
    stats: dict[str, Any],
    recent_stats: list[dict[str, Any]],
    past_covered_ids: dict[str, str],
) -> str:
    """Build synthesizer prompt with {{VALID_COUNT}} and {{DOSSIERS_JSON}} placeholders for agy_workflow.py."""
    stats_json = json.dumps(
        {"this_week": stats, "prior_weeks": recent_stats},
        ensure_ascii=False,
        indent=2,
    )
    past_ids_sample = sorted(past_covered_ids.keys())[-60:]

    return f"""你是一位资深 AI 系统与工程研究员，每周为「AI Infra（含推理优化）与 Agent 工程一线工程师」撰写《Weekly AI Paper Digest》。

【聚焦范围（已精简，彻底聚焦 2 大主轴）】
1. **AI Infra & 推理系统**：KV Cache、Speculative Decoding、MoE Serving、PD 分离与调度、GPU Kernel、低比特量化、分布式训练/服务栈（vLLM / SGLang / TensorRT-LLM / Ray）、显存带宽/能耗/TCO。
2. **Agent 工程与运行时**：Agent Runtime / Harness / Loop 工程、长程上下文压缩与记忆、Tool Use / MCP / Sandbox / 缓存、Coding / CLI / Computer-Use Agent 系统、Agent 安全与审计基础设施、Agent-as-Optimizer（如自动 Kernel/系统优化）。
*(说明：已彻底剔除 SFT、经典 RLHF/DPO 与非系统向内容，无需为这些方向凑篇幅。)*

【写作风格】
- 简体中文为主，专业术语、论文标题、系统名称与指标保留英文原词（KV cache、TTFT、TPOT、PD disaggregation、harness、MCP、sandbox、TCO、ROI），使用中文全角标点。
- 务实、犀利、去伪存真，用第二人称（“你”）直接给同行讲清楚：能直接拿来用什么、前置条件是什么、哪些数字有水分、哪些方向短期别浪费时间。
- 宁缺毋滥：Top List 精选 **6–8 篇**（按 **A. AI Infra & 推理系统** 和 **B. Agent 工程与运行时** 分两大块，各 3–4 篇），其余高信号但未入榜的放在「其他值得关注的信号」（3–5 条一句话备案）。

【绝对硬性格式与零幻觉约束】
1. **严禁输出 YAML/TOML Frontmatter**（绝对不要以 `---` 开头）。
2. **严禁输出任何开场白、检索过程独白或 Markdown 代码块包裹**（不要用 ```markdown）；**第一行必须逐字是 `# Weekly AI Paper Digest`**。
3. **严禁使用 `**# ...**` 或 `**## ...**`** 粗体包裹标题；必须使用标准 `#` / `##` / `###`。
4. **全文禁止任何 Emoji，禁止使用 Markdown 引用块（`>`）**。
5. **100% 零幻觉引用**：你只能引用下方「本周精读档案 JSON」中提供的论文/文章，**严禁编造或引入列表之外的任何 arXiv ID、URL 或实验数字**；每篇 Top List 与备案条目都必须附带与档案完全一致的可点击 Markdown 链接（如 `[arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)` 或原文链接）。
6. 严禁重复收录近 8 周已报道 ID：{json.dumps(past_ids_sample, ensure_ascii=False)}。

【本周真实统计数据（用于 Section 1 客观趋势判断）】
{stats_json}

【本周精读档案 JSON（共 {{{{VALID_COUNT}}}} 篇，按评分降序）】
{{{{DOSSIERS_JSON}}}}

请严格按以下 5 节结构输出完整 Markdown 正文（保持 5 个二级标题顺序与名称完全一致）：

# Weekly AI Paper Digest

**时间窗口**：{start_date} ~ {end_date}（基于 arXiv / Hugging Face Daily Papers 及核心工程博客）
**视角**：AI Infra（含推理优化） / Agent 工程

---

## 1. 本周趋势总结

- **两大主轴活跃度**：结合本周真实抓取统计，对比 AI Infra（含推理）与 Agent 工程的投稿密度与含金量差异。
- **明显升温信号**：列出 2–3 个具体升温子方向（含两大主轴的交叉点，如 Agent 流量如何倒逼推理/KV/Sandbox 演进）。
- **降温 / 噪音信号**：指出 1–2 个水分大、工程转化率低的方向。
- **整体判断**：1–2 句话提炼本周最核心的工程主线。

---

## 2. 重点论文（Top List）

### A. AI Infra & 推理系统

#### 1. <English Paper Title>
[arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX) · YYYY-MM-DD · <机构/开源栈或代码状态>

- **一句话总结**：核心系统问题 + 关键方法。
- **核心贡献**：2–3 要点，只写档案中已核验的机制与量化结果。
- **工程价值**：定级（**极高** / **高** / **中高** / **中**）+ 在生产栈中的落地路径、前提边界与水分提醒。
- **是否值得精读**：明确建议（**必读** / **强烈推荐** / **选择性精读** / **仅看结论**）及推荐重点读哪部分。

（依次列出 AI Infra 板块 3–4 篇）

### B. Agent 工程与运行时

（接续编号，依次列出 Agent 工程板块 3–4 篇，格式同上）

### 其他值得关注的信号
- 3–5 条次级高信号工作，每条 1 句话 + 可点击链接，说明为何值得备案但未入 Top List。

---

## 3. 关键趋势判断

- **有没有新研究范式？**：明确判断并给出本周论文证据。
- **从研究走向工程的信号**：2–3 个已进入主流框架、标准化协议或生产架构的具体信号。
- **未来 1–3 个月可能爆发的方向**：2–3 个高概率演进方向及触发条件。

---

## 4. 工程师行动建议（重点）

**视角锚定**：假设你做 AI Infra（推理/分布式系统）或 Agent 工程与运行时。

### 本周最值得深入研究的 3 个方向
1. **<方向 1>**：为什么现在投入 ROI 最高，具体建议验证什么。
2. **<方向 2>**：同上。
3. **<方向 3>**：同上。

### 值得“复现 / 源码阅读”的论文
| 优先级 | 论文 / 项目 | 建议动作与关注重点 |
|---|---|---|
| P0 | ... | ... |
| P1 | ... | ... |
| P2 | ... | ... |

### 短期内不值得投入（避免浪费时间）
- 2–3 个避坑方向及理由。

---

## 5. 风险与噪音分析

- **本周最大“噪音方向”**：指出当前论文多但工程转化率低的泡沫方向及识别特征。
- **本周最有潜力但论文不多的方向**：指出 1–2 个供给稀缺但长期工程价值极高的方向。

**一句话决策建议**：用 1–2 句斩钉截铁的话，总结本周最应该优先落地的一件事和最应该果断跳过的一件事。
"""


def build_synthesizer_prompt(
    start_date: str,
    end_date: str,
    stats: dict[str, Any],
    recent_stats: list[dict[str, Any]],
    past_covered_ids: dict[str, str],
    reader_results: list[dict[str, Any]],
) -> str:
    valid_items = [r for r in reader_results if r.get("domain") != "skip"]
    valid_items.sort(key=lambda x: float(x.get("rank_score", 0)), reverse=True)
    tmpl = build_synthesizer_prompt_template(start_date, end_date, stats, recent_stats, past_covered_ids)
    return (
        tmpl.replace("{{VALID_COUNT}}", str(len(valid_items)))
        .replace("{{DOSSIERS_JSON}}", json.dumps(valid_items, ensure_ascii=False, indent=2))
    )


def build_repair_prompt(
    draft_md: str,
    errors: list[str],
    allowed_items: list[dict[str, Any]],
) -> str:
    allowed_brief = "\n".join(
        f"- `{x['id']}` | {x['title']} | {x['url']} | {x['published_date']}"
        for x in allowed_items
    )
    err_lines = "\n".join(f"- {e}" for e in errors)
    return f"""以下生成的《Weekly AI Paper Digest》Markdown 未通过自动化门禁校验，请精准修复所有报错项，同时保持原有高质量分析内容与 5 节结构不变。

【校验报错列表】
{err_lines}

【允许引用的合法候选列表（严禁引入列表之外的 arXiv ID 或链接）】
{allowed_brief}

【硬性要求】
- 直接输出修复后的完整 Markdown 正文（不要用 ```markdown 代码块包裹，不要任何解释文字）。
- 第一行必须逐字是 `# Weekly AI Paper Digest`，无 Frontmatter，无 Emoji，无 `>` 引用块，无 `**#` 粗体标题。

【待修复原文】
{draft_md}
"""
