"""Self-contained Antigravity `run_workflow` script: batched parallel deep read -> weekly digest synthesis.

Executed via `agy -p` calling `run_workflow(ScriptPath=..., Args={"input_path": ...})`.
Must not import local project modules (run_workflow scripts only import Python stdlib).
"""

import json
from pathlib import Path

input_path = Path(args["input_path"])
payload = json.loads(input_path.read_text(encoding="utf-8"))

batches = payload["batches"]
batch_reader_schema = payload["batch_reader_schema"]
reader_model = payload.get("reader_model_tier", "flash")
writer_model = payload.get("writer_model_tier", "inherit")
reader_results_path = Path(payload["reader_results_path"])
draft_output_path = Path(payload["draft_output_path"])
synth_prompt_template = payload["synthesizer_prompt_template"]

total_papers = sum(len(b["paper_ids"]) for b in batches)
phase(f"Parallel Batch Deep Read ({len(batches)} batches, {total_papers} papers)")
log(f"Starting {len(batches)} parallel batch readers ({total_papers} papers) using model tier '{reader_model}'...")


def make_batch_reader(batch):
    ids_label = ", ".join(batch["paper_ids"])
    return agent(
        prompt=batch["batch_prompt"],
        schema=batch_reader_schema,
        role=f"Batch {batch['batch_index']}/{len(batches)} ({len(batch['paper_ids'])} papers: {ids_label[:36]})",
        model=reader_model,
    )


batch_outputs = await parallel(batches, make_batch_reader)
reader_results = []
for b_out in batch_outputs:
    if isinstance(b_out, dict) and isinstance(b_out.get("papers"), list):
        reader_results.extend(b_out["papers"])

reader_results_path.write_text(
    json.dumps(reader_results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

valid_items = [r for r in reader_results if r.get("domain") != "skip"]
valid_items.sort(key=lambda x: float(x.get("rank_score", 0)), reverse=True)
log(f"Parallel batch deep read finished: {len(valid_items)}/{len(reader_results)} items kept after engineering audit.")

phase("Synthesize Weekly Digest")
dossiers_json = json.dumps(valid_items, ensure_ascii=False, indent=2)
synth_prompt = (
    synth_prompt_template
    .replace("{{VALID_COUNT}}", str(len(valid_items)))
    .replace("{{DOSSIERS_JSON}}", dossiers_json)
)

log(f"Synthesizing final Weekly AI Paper Digest using model tier '{writer_model}'...")
draft_md = await agent(
    prompt=synth_prompt,
    schema={"type": "string"},
    role="Synthesize Weekly Digest",
    model=writer_model,
)

cleaned = draft_md.strip()
if cleaned.startswith("```"):
    lines = cleaned.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    cleaned = "\n".join(lines).strip()

draft_output_path.write_text(cleaned + "\n", encoding="utf-8")
log(f"Wrote draft digest ({len(cleaned)} chars) to {draft_output_path}")
print(
    json.dumps(
        {
            "status": "ok",
            "batches": len(batches),
            "read_items": len(reader_results),
            "valid_items": len(valid_items),
            "draft_chars": len(cleaned),
            "draft_path": str(draft_output_path),
        }
    )
)
