"""Safe git commit & push helper for automated weekly publishing."""

from __future__ import annotations

import subprocess
from pathlib import Path


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )


def git_publish_weekly(
    repo_root: Path,
    target_md: Path,
    week_date: str,
    branch: str = "main",
    remote: str = "origin",
) -> bool:
    """Safely pull --rebase, stage ONLY content/weekly/YYYY-MM-DD.md, commit, and push."""
    rel_path = str(target_md.relative_to(repo_root))

    cur_branch = _run_git(repo_root, "rev-parse", "--abbrev-ref", "HEAD")
    if cur_branch.returncode != 0:
        raise RuntimeError(f"git rev-parse failed: {cur_branch.stderr}")
    active = cur_branch.stdout.strip()
    if active != branch:
        raise RuntimeError(f"Refusing to push: current branch is '{active}', expected '{branch}'")

    # Pull latest remote commits before committing (autostash keeps unrelated local files safe)
    pull = _run_git(repo_root, "pull", "--rebase", "--autostash", remote, branch)
    if pull.returncode != 0:
        raise RuntimeError(f"git pull --rebase failed:\n{pull.stderr or pull.stdout}")

    add = _run_git(repo_root, "add", "--", rel_path)
    if add.returncode != 0:
        raise RuntimeError(f"git add failed: {add.stderr}")

    diff_check = _run_git(repo_root, "diff", "--cached", "--quiet", "--", rel_path)
    if diff_check.returncode == 0:
        print(f"[publish] No changes staged for {rel_path}; skipping commit & push.")
        return False

    commit_msg = f"weekly: {week_date}"
    commit = _run_git(repo_root, "commit", "-m", commit_msg, "--", rel_path)
    if commit.returncode != 0:
        raise RuntimeError(f"git commit failed:\n{commit.stderr or commit.stdout}")

    push = _run_git(repo_root, "push", remote, branch)
    if push.returncode != 0:
        raise RuntimeError(f"git push failed:\n{push.stderr or push.stdout}")

    print(f"[publish] Pushed {rel_path} to {remote}/{branch} (commit: '{commit_msg}').")
    return True
