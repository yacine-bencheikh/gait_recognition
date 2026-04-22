"""
AES-256-GCM encryption for biometric templates at rest.

Key management
--------------
A 32-byte master key is generated once and persisted to
security/keys/master.key (chmod 600).  In production replace with
an HSM / cloud KMS.

Wire format (single BLOB column in SQLite)
------------------------------------------
  [12-byte nonce] + [ciphertext + 16-byte GCM tag]
"""

import os
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from config import MASTER_KEY_PATH


def _ensure_key_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_or_create_key(path: Path = MASTER_KEY_PATH) -> bytes:
    """Return the AES-256 master key, creating it on first run."""
    path = Path(path)
    _ensure_key_dir(path)
    if path.exists():
        return path.read_bytes()
    key = os.urandom(32)    # 256 bits
    path.write_bytes(key)
    try:
        path.chmod(0o600)   # owner-only read/write
    except NotImplementedError:
        pass                # Windows does not support POSIX chmod
    print(f"  [security] New AES-256 master key generated -> {path}")
    return key


def encrypt_template(plaintext: bytes, key: bytes) -> bytes:
    """Encrypt plaintext bytes with AES-256-GCM.

    Returns a single blob: 12-byte nonce ‖ ciphertext ‖ 16-byte GCM tag.
    """
    aesgcm = AESGCM(key)
    nonce  = os.urandom(12)           # 96-bit nonce (recommended for GCM)
    ct     = aesgcm.encrypt(nonce, plaintext, None)   # ct = ciphertext + tag
    return nonce + ct


def decrypt_template(blob: bytes, key: bytes) -> bytes:
    """Decrypt a blob produced by encrypt_template()."""
    aesgcm = AESGCM(key)
    nonce  = blob[:12]
    ct     = blob[12:]                # ciphertext + tag
    return aesgcm.decrypt(nonce, ct, None)
