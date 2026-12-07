"""SQLite history store for deduplication and weekly trend statistics."""

from __future__ import annotations

import datetime as dt
import re
import sqlite3
from pathlib import Path
from typing import Iterable

ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")
DATE_FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.md$")


def normalize_arxiv_id(raw_id: str) -> str:
    """Strip version suffix (v1/v2) and prefix from an arXiv ID."""
    cleaned = raw_id.strip()
    cleaned = re.sub(r"^https?://arxiv\.org/(?:abs|pdf|html)/", "", cleaned)
    cleaned = re.sub(r"^arXiv:", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\.pdf$", "", cleaned)
    cleaned = re.sub(r"v\d+$", "", cleaned)
    return cleaned.strip()


class HistoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS covered_papers (
                arxiv_id TEXT NOT NULL,
                week_date TEXT NOT NULL,
                title TEXT DEFAULT '',
                url TEXT DEFAULT '',
                source TEXT DEFAULT 'weekly_md',
                PRIMARY KEY (arxiv_id, week_date)
            );
            CREATE INDEX IF NOT EXISTS idx_covered_week ON covered_papers(week_date);

            CREATE TABLE IF NOT EXISTS weekly_stats (
                week_date TEXT PRIMARY KEY,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                total_fetched INTEGER DEFAULT 0,
                ai_infra_count INTEGER DEFAULT 0,
                agent_eng_count INTEGER DEFAULT 0,
                top_list_count INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def seed_from_weekly_dir(self, weekly_dir: Path) -> int:
        """Scan existing content/weekly/YYYY-MM-DD.md files and record cited arXiv IDs."""
        if not weekly_dir.exists():
            return 0
        inserted = 0
        for md_file in sorted(weekly_dir.glob("*.md")):
            m = DATE_FILE_RE.match(md_file.name)
            if not m:
                continue
            week_date = m.group(1)
            text = md_file.read_text(encoding="utf-8", errors="ignore")
            ids = sorted(set(ARXIV_ID_RE.findall(text)))
            for aid in ids:
                cur = self.conn.execute(
                    """
                    INSERT OR IGNORE INTO covered_papers (arxiv_id, week_date, title, url, source)
                    VALUES (?, ?, '', ?, 'seeded')
                    """,
                    (aid, week_date, f"https://arxiv.org/abs/{aid}"),
                )
                inserted += cur.rowcount
        self.conn.commit()
        return inserted

    def get_recently_covered_ids(self, target_date: str, weeks: int = 8) -> dict[str, str]:
        """Return {arxiv_id: most_recent_week_date} covered within `weeks` prior to target_date."""
        end_dt = dt.date.fromisoformat(target_date)
        start_dt = end_dt - dt.timedelta(days=weeks * 7)
        rows = self.conn.execute(
            """
            SELECT arxiv_id, MAX(week_date) AS last_week
            FROM covered_papers
            WHERE week_date >= ? AND week_date < ?
            GROUP BY arxiv_id
            """,
            (start_dt.isoformat(), target_date),
        ).fetchall()
        return {row["arxiv_id"]: row["last_week"] for row in rows}

    def get_recent_weekly_stats(self, target_date: str, limit: int = 4) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT week_date, start_date, end_date, total_fetched,
                   ai_infra_count, agent_eng_count, top_list_count
            FROM weekly_stats
            WHERE week_date < ?
            ORDER BY week_date DESC
            LIMIT ?
            """,
            (target_date, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def record_week(
        self,
        week_date: str,
        start_date: str,
        end_date: str,
        covered_items: Iterable[tuple[str, str, str]],
        total_fetched: int,
        ai_infra_count: int,
        agent_eng_count: int,
        top_list_count: int,
    ) -> None:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        for arxiv_id, title, url in covered_items:
            nid = normalize_arxiv_id(arxiv_id)
            if not nid:
                continue
            self.conn.execute(
                """
                INSERT OR REPLACE INTO covered_papers (arxiv_id, week_date, title, url, source)
                VALUES (?, ?, ?, ?, 'pipeline')
                """,
                (nid, week_date, title, url),
            )
        self.conn.execute(
            """
            INSERT OR REPLACE INTO weekly_stats (
                week_date, start_date, end_date, total_fetched,
                ai_infra_count, agent_eng_count, top_list_count, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                week_date,
                start_date,
                end_date,
                total_fetched,
                ai_infra_count,
                agent_eng_count,
                top_list_count,
                now,
            ),
        )
        self.conn.commit()
