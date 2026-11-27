"""Durable case events and an at-most-once submission guard for the mock API."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


class History:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
              CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, vehicle TEXT, session TEXT, time TEXT,
                kind TEXT, data TEXT);
              CREATE INDEX IF NOT EXISTS case_events ON events(vehicle,session,id);
              CREATE TABLE IF NOT EXISTS submissions (
                vehicle TEXT, session TEXT, state TEXT, payload TEXT, receipt TEXT,
                PRIMARY KEY(vehicle,session));
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def log(self, case, kind, **data):
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.connection() as db:
            row = db.execute("INSERT INTO events(vehicle,session,time,kind,data) VALUES(?,?,?,?,?)",
                             (*case, stamp, kind, json.dumps(data, ensure_ascii=False)))
            return row.lastrowid

    def events(self, case):
        with self.connection() as db:
            rows = db.execute("SELECT id,time,kind,data FROM events WHERE vehicle=? AND session=? ORDER BY id", case)
            return [{**dict(row), "data": json.loads(row["data"])} for row in rows]

    def reserve(self, case, payload):
        with self.connection() as db:
            result = db.execute("INSERT OR IGNORE INTO submissions VALUES(?,?,'pending',?,NULL)",
                                (*case, json.dumps(payload, ensure_ascii=False)))
            return result.rowcount == 1

    def finish(self, case, state, receipt):
        with self.connection() as db:
            db.execute("UPDATE submissions SET state=?,receipt=? WHERE vehicle=? AND session=?",
                       (state, json.dumps(receipt, ensure_ascii=False), *case))

    def release_rejected(self, case):
        with self.connection() as db:
            db.execute("DELETE FROM submissions WHERE vehicle=? AND session=? AND state='pending'", case)

    def submission(self, case):
        with self.connection() as db:
            row = db.execute("SELECT * FROM submissions WHERE vehicle=? AND session=?", case).fetchone()
        if row:
            return {**dict(row), "payload": json.loads(row["payload"]),
                    "receipt": json.loads(row["receipt"] or "null")}
