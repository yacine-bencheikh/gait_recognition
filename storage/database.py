"""
SQLite biometric store with AES-256-GCM encrypted template blobs.

Schema
------
  subjects             – pseudonymised identity registry (civil data separated)
  biometric_templates  – encrypted feature vectors, one row per enrolment

GDPR compliance
---------------
  • Pseudonymisation  : only pseudo_id (UUID) stored, no real name/email
  • Data separation   : identity info must be kept in a separate system
  • Right to erasure  : delete_subject() hard-deletes all rows
  • Retention policy  : purge_expired() removes templates older than RETENTION_DAYS
"""

import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from config import DB_PATH, RETENTION_DAYS


# ── Connection helper ─────────────────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# ── Schema initialisation ─────────────────────────────────────────────────────

def init_db() -> None:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS subjects (
            pseudo_id   TEXT PRIMARY KEY,
            enrolled_at TEXT NOT NULL,
            role        TEXT NOT NULL DEFAULT 'subject',
            is_active   INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS biometric_templates (
            template_id     TEXT PRIMARY KEY,
            pseudo_id       TEXT NOT NULL
                                REFERENCES subjects(pseudo_id) ON DELETE CASCADE,
            sequence_type   TEXT NOT NULL,
            encrypted_blob  BLOB NOT NULL,
            created_at      TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_tpl_pseudo_id
            ON biometric_templates(pseudo_id);
    """)
    conn.commit()
    conn.close()


# ── Write operations ──────────────────────────────────────────────────────────

def enroll_subject(pseudo_id: str, role: str = 'subject') -> str:
    """Register a pseudonymised subject (idempotent)."""
    now  = datetime.now(timezone.utc).isoformat()
    conn = _get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO subjects (pseudo_id, enrolled_at, role) VALUES (?, ?, ?)",
        (pseudo_id, now, role),
    )
    conn.commit()
    conn.close()
    return pseudo_id


def store_template(pseudo_id: str, sequence_type: str,
                   encrypted_blob: bytes) -> str:
    """Store one encrypted biometric template; returns the new template_id."""
    template_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    conn = _get_conn()
    conn.execute(
        """INSERT INTO biometric_templates
               (template_id, pseudo_id, sequence_type, encrypted_blob, created_at)
           VALUES (?, ?, ?, ?, ?)""",
        (template_id, pseudo_id, sequence_type, encrypted_blob, now),
    )
    conn.commit()
    conn.close()
    return template_id


# ── Read operations ───────────────────────────────────────────────────────────

def get_gallery_templates() -> list[dict]:
    """Return all active gallery (nm-01) encrypted templates."""
    conn = _get_conn()
    rows = conn.execute(
        """SELECT t.pseudo_id, t.encrypted_blob, t.sequence_type
             FROM biometric_templates t
             JOIN subjects s ON t.pseudo_id = s.pseudo_id
            WHERE s.is_active = 1 AND t.sequence_type = 'nm-01'"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_templates() -> list[dict]:
    """Return all active templates (gallery + probe)."""
    conn = _get_conn()
    rows = conn.execute(
        """SELECT t.pseudo_id, t.encrypted_blob, t.sequence_type, t.created_at
             FROM biometric_templates t
             JOIN subjects s ON t.pseudo_id = s.pseudo_id
            WHERE s.is_active = 1"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_subjects() -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT pseudo_id, enrolled_at, role FROM subjects WHERE is_active = 1"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── GDPR operations ───────────────────────────────────────────────────────────

def delete_subject(pseudo_id: str) -> bool:
    """
    GDPR Article 17 – Right to erasure.
    Hard-deletes the subject and all their templates (CASCADE).
    Returns True if the subject existed.
    """
    conn = _get_conn()
    conn.execute("DELETE FROM subjects WHERE pseudo_id = ?", (pseudo_id,))
    deleted = conn.total_changes > 0
    conn.commit()
    conn.close()
    return deleted


def purge_expired() -> int:
    """
    GDPR Article 5(1)(e) – Storage limitation.
    Remove templates older than RETENTION_DAYS.  Returns count of deleted rows.
    """
    cutoff = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).isoformat()
    conn   = _get_conn()
    conn.execute("DELETE FROM biometric_templates WHERE created_at < ?", (cutoff,))
    n = conn.total_changes
    conn.commit()
    conn.close()
    return n
