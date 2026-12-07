# Weekly AI Paper Digest Automation (AI Infra + Agent Engineering)

Hybrid local pipeline for `/home/nh/workshop/frontier-papers`:
- **Python (stdlib only)**: deterministic arXiv + Hugging Face Daily Papers + engineering blog RSS fetch, SQLite 8-week dedup, domain prefilter, arXiv HTML full-text extraction, zero-hallucination validator, Hugo build smoke test, and safe `git push`.
- **Antigravity (`agy -p` + `run_workflow`)**: Top-15 triage (`gemini-4-hydrogen-medium`), 3-way batched parallel deep read (`flash`, 5 papers/batch), and final Weekly Digest synthesis (`gemini-4-neon-medium`).

## Quick Start

```bash
# Dry-run for the most recent Saturday (generates & validates content/weekly/YYYY-MM-DD.md, does NOT git push)
python3 tools/weekly_digest/run.py --dry-run

# Specify an explicit Saturday date and overwrite if it already exists
python3 tools/weekly_digest/run.py --date 2026-12-05 --dry-run --force

# Re-run only from synthesis/validation after tweaking prompts.py (uses cached fetch/enrich files)
python3 tools/weekly_digest/run.py --date 2026-12-05 --from-stage synthesize --dry-run --force

# Full automated run with git commit & push to main (triggers GitHub Pages CI)
python3 tools/weekly_digest/run.py --push
```

## Crontab Example (Every Saturday 05:00)

Run `crontab -e` and add:

```cron
PATH=/home/nh/.local/bin:/usr/local/bin:/usr/bin:/bin
0 5 * * 6 cd /home/nh/workshop/frontier-papers && /usr/bin/python3 tools/weekly_digest/run.py --push >> /home/nh/workshop/frontier-papers/tools/weekly_digest/.cache/cron.log 2>&1
```

## Optional Third-Party Model for Triage

In `tools/weekly_digest/config.json`, change `triage.backend` to `"openai"` and set `openai_base_url`, `openai_api_key_env`, and `openai_model` to use any OpenAI-compatible API for Stage 3b triage while keeping `agy` Gemini for deep reading and writing.
