"""
Structured audit log with HMAC-SHA256 tamper-evident signatures.

Each log line is a JSON object written to logs/audit.jsonl.
The 'signature' field is an HMAC-SHA256 hex-digest of the remaining
fields (serialised with sorted keys, no spaces) using a 32-byte secret
stored in security/keys/hmac.key.

Log entry schema
----------------
  timestamp   : ISO-8601 UTC
  event_type  : string  (e.g. 'IDENTIFY', 'ENROLL', 'AUTH_FAILED')
  actor       : string  (user_id or 'system')
  success     : bool
  details     : object  (event-specific metadata)
  signature   : hex-string  (HMAC-SHA256)
"""

import hmac
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from config import LOG_FILE, HMAC_KEY_PATH


# ── Key management ────────────────────────────────────────────────────────────

_hmac_key: bytes | None = None


def _get_hmac_key() -> bytes:
    global _hmac_key
    if _hmac_key is not None:
        return _hmac_key

    path = Path(HMAC_KEY_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        _hmac_key = path.read_bytes()
    else:
        _hmac_key = os.urandom(32)
        path.write_bytes(_hmac_key)
        try:
            path.chmod(0o600)
        except NotImplementedError:
            pass
        print(f"  [audit] New HMAC key generated -> {path}")

    return _hmac_key


# ── Signing ───────────────────────────────────────────────────────────────────

def _sign(entry: dict) -> str:
    """Return HMAC-SHA256 hex-digest of the entry (sorted-key JSON, compact)."""
    content = json.dumps(entry, sort_keys=True, separators=(',', ':'))
    return hmac.new(_get_hmac_key(), content.encode('utf-8'),
                    hashlib.sha256).hexdigest()


# ── Public API ────────────────────────────────────────────────────────────────

def log_event(event_type: str, actor: str = 'system',
              details: dict | None = None, success: bool = True) -> None:
    """Append a signed entry to the audit log."""
    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)

    entry: dict = {
        'timestamp':  datetime.now(timezone.utc).isoformat(),
        'event_type': event_type,
        'actor':      actor,
        'success':    success,
        'details':    details or {},
    }
    entry['signature'] = _sign({k: v for k, v in entry.items()})

    with open(LOG_FILE, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(entry, separators=(',', ':')) + '\n')


def verify_log_integrity() -> tuple[int, int]:
    """
    Verify the HMAC signature of every log entry.

    Returns (valid_count, tampered_count).
    """
    valid, tampered = 0, 0
    log_path = Path(LOG_FILE)
    if not log_path.exists():
        return 0, 0

    with open(log_path, 'r', encoding='utf-8') as fh:
        for raw_line in fh:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            entry = json.loads(raw_line)
            stored_sig = entry.pop('signature', '')
            expected   = _sign(entry)
            if hmac.compare_digest(stored_sig, expected):
                valid += 1
            else:
                tampered += 1

    return valid, tampered
