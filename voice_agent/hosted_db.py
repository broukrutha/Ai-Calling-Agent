"""Neon adapter for the console's fixed SQL statements. All values stay bound."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

_lock = threading.Lock()
_initialized = False
_NOW = "to_char(current_timestamp AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS')"
_ISO = """to_char(current_timestamp AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"')"""


def bootstrap(conn):
    global _initialized
    from voice_agent.booking.store import _SCHEMA

    with _lock:
        if _initialized:
            return
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(78591132)")
            schema = _SCHEMA.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY")
            schema = schema.replace("datetime('now')", _NOW)
            schema = schema.replace("strftime('%Y-%m-%dT%H:%M:%fZ', 'now')", _ISO)
            conn.execute(schema)
            conn.execute("ALTER TABLE bookings ADD COLUMN IF NOT EXISTS ref_code TEXT")
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS bookings_ref ON bookings(ref_code)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS console_data (name TEXT PRIMARY KEY, revision BIGINT DEFAULT 1, body TEXT NOT NULL)"
            )
        _initialized = True


class Database:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, query, params=()):
        sql = query.replace("?", "%s").replace("datetime('now')", _NOW)
        sql = sql.replace(
            "strftime('%s', 'now') - strftime('%s', answered_at)",
            "EXTRACT(EPOCH FROM (current_timestamp AT TIME ZONE 'UTC' - answered_at::timestamp))",
        )
        if "INSERT OR REPLACE INTO traces" in sql:
            sql = sql.replace("INSERT OR REPLACE", "INSERT") + " ON CONFLICT (id) DO NOTHING"
        return self.conn.execute(sql, params or None)


@contextmanager
def connection():
    with psycopg.connect(
        os.environ["VOICE_DATABASE_URL"], row_factory=dict_row, prepare_threshold=None, connect_timeout=10
    ) as conn:
        if not _initialized:
            bootstrap(conn)
        yield Database(conn)


def get_data(name):
    with connection() as db:
        return db.execute("SELECT body FROM console_data WHERE name=?", (name,)).fetchone()


def save_data(name, body):
    with connection() as db:
        db.execute(
            """INSERT INTO console_data(name,body) VALUES(?,?)
                      ON CONFLICT(name) DO UPDATE SET body=excluded.body,revision=console_data.revision+1""",
            (name, body),
        )
