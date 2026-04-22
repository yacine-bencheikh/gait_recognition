"""
FastAPI verification API for the gait recognition system.

Endpoints
---------
  GET  /health                 – liveness probe (no auth)
  POST /auth/token             – obtain a JWT (username + password)
  POST /enroll                 – enroll a biometric template  [OPERATOR / ADMIN]
  POST /identify               – identify from a GEI vector   [OPERATOR / ADMIN]
  GET  /subjects               – list enrolled subjects        [AUDITOR / ADMIN]
  DELETE /subjects/{pseudo_id} – GDPR right-to-erasure         [ADMIN]
  GET  /audit/logs             – read the audit trail          [AUDITOR / ADMIN]

Authentication
--------------
  Bearer JWT in the Authorization header.
  Obtain a token via POST /auth/token.

Demo credentials (change in production)
  admin    / admin123   -> role ADMIN
  operator / op123      -> role OPERATOR
  auditor  / audit123   -> role AUDITOR

GEI wire format
---------------
  gei_b64: base64url-encoded raw bytes of a float32 numpy array (shape 16384,)
"""

import base64
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import jwt
import numpy as np
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from audit.logger import log_event
from config import API_HOST, API_PORT, MODEL_SAVE_PATH
from security.auth import create_token, verify_token
from security.encryption import decrypt_template, encrypt_template, load_or_create_key
from security.rbac import Permission, check_permission
from storage.database import (
    delete_subject,
    enroll_subject,
    get_all_templates,
    list_subjects,
    store_template,
)

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Gait Recognition API",
    description="GDPR & EU AI Act compliant biometric identification system",
    version="1.0.0",
)

bearer_scheme = HTTPBearer()

# Hard-coded demo user store (replace with a DB in production)
_DEMO_USERS = {
    "admin":    {"password": "admin123",  "role": "ADMIN"},
    "operator": {"password": "op123",     "role": "OPERATOR"},
    "auditor":  {"password": "audit123",  "role": "AUDITOR"},
}


# ── Lazy-loaded globals ───────────────────────────────────────────────────────

_model:   dict | None  = None
_enc_key: bytes | None = None


def _get_model() -> dict:
    global _model
    if _model is None:
        if not Path(MODEL_SAVE_PATH).exists():
            raise HTTPException(
                status_code=503,
                detail="Model not found. Run `python main.py` first.",
            )
        with open(MODEL_SAVE_PATH, "rb") as f:
            _model = pickle.load(f)
    return _model


def _get_enc_key() -> bytes:
    global _enc_key
    if _enc_key is None:
        _enc_key = load_or_create_key()
    return _enc_key


# ── Auth helpers ──────────────────────────────────────────────────────────────

def _current_user(
    creds: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> dict:
    try:
        return verify_token(creds.credentials)
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=401, detail=f"Invalid token: {exc}")


def _require(permission: Permission):
    """FastAPI dependency factory that enforces an RBAC permission."""
    def _dep(user: dict = Depends(_current_user)) -> dict:
        if not check_permission(user.get("role", ""), permission):
            raise HTTPException(
                status_code=403,
                detail=f"Role '{user.get('role')}' lacks permission: {permission}",
            )
        return user
    return _dep


# ── Request / Response schemas ────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str


class EnrollRequest(BaseModel):
    pseudo_id:     str
    gei_b64:       str   # base64-encoded float32 bytes
    sequence_type: str   = "nm-01"
    consent:       bool  # GDPR Article 7 – explicit consent required


class IdentifyRequest(BaseModel):
    gei_b64: str


class IdentifyResponse(BaseModel):
    predicted_id:      str
    distance:          float
    confidence:        str
    processing_time_ms: float


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def root():
    """Open http://127.0.0.1:8000/ in a browser → interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
def health():
    return {
        "status":       "ok",
        "timestamp":    datetime.now(timezone.utc).isoformat(),
        "model_ready":  Path(MODEL_SAVE_PATH).exists(),
    }


@app.post("/auth/token", response_model=TokenResponse, tags=["Auth"])
def login(req: LoginRequest):
    user = _DEMO_USERS.get(req.username)
    if not user or user["password"] != req.password:
        log_event("AUTH_FAILED", actor=req.username, success=False)
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_token(req.username, user["role"])
    log_event("AUTH_SUCCESS", actor=req.username,
              details={"role": user["role"]})
    return TokenResponse(access_token=token, role=user["role"])


@app.post("/enroll", tags=["Biometric"])
def enroll(req: EnrollRequest,
           user: dict = Depends(_require(Permission.ENROLL))):
    """
    Enroll a GEI feature vector.

    The GEI must be base64-encoded raw bytes of a float32 numpy array
    with 16 384 elements (128 × 128 flattened).
    GDPR: consent field must be True.
    """
    if not req.consent:
        raise HTTPException(
            status_code=400,
            detail="GDPR Article 7: explicit consent is required for biometric enrollment.",
        )
    try:
        raw = base64.b64decode(req.gei_b64)
        feature_vec = np.frombuffer(raw, dtype=np.float32)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid GEI data: {exc}")

    blob        = encrypt_template(feature_vec.tobytes(), _get_enc_key())
    enroll_subject(req.pseudo_id)
    template_id = store_template(req.pseudo_id, req.sequence_type, blob)

    log_event("ENROLL", actor=user["sub"], details={
        "pseudo_id":     req.pseudo_id,
        "sequence_type": req.sequence_type,
        "template_id":   template_id,
    })
    return {"status": "enrolled", "template_id": template_id,
            "pseudo_id": req.pseudo_id}


@app.post("/identify", response_model=IdentifyResponse, tags=["Biometric"])
def identify(req: IdentifyRequest,
             user: dict = Depends(_require(Permission.IDENTIFY))):
    """
    Rank-1 closed-set identification.

    Accepts a base64-encoded float32 GEI vector and returns the best
    matching enrolled identity together with the Euclidean distance and
    a qualitative confidence level.
    """
    t0 = time.perf_counter()
    model = _get_model()

    try:
        raw       = base64.b64decode(req.gei_b64)
        probe_vec = np.frombuffer(raw, dtype=np.float32).reshape(1, -1)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid GEI data: {exc}")

    probe_pca             = model["extractor"].transform(probe_vec)
    y_pred, dists, _      = model["classifier"].predict(probe_pca)
    predicted_id          = str(y_pred[0])
    distance              = float(dists[0])
    processing_ms         = (time.perf_counter() - t0) * 1000

    # Qualitative confidence based on empirical distance quartiles
    if distance < 50:
        confidence = "HIGH"
    elif distance < 120:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    log_event("IDENTIFY", actor=user["sub"], details={
        "predicted_id":   predicted_id,
        "distance":       round(distance, 4),
        "confidence":     confidence,
        "processing_ms":  round(processing_ms, 2),
    })
    return IdentifyResponse(
        predicted_id=predicted_id,
        distance=distance,
        confidence=confidence,
        processing_time_ms=processing_ms,
    )


@app.get("/subjects", tags=["Administration"])
def get_subjects(user: dict = Depends(_require(Permission.LIST_SUBJECTS))):
    subjects = list_subjects()
    log_event("LIST_SUBJECTS", actor=user["sub"],
              details={"count": len(subjects)})
    return {"subjects": subjects, "count": len(subjects)}


@app.delete("/subjects/{pseudo_id}", tags=["Administration"])
def erase_subject(pseudo_id: str,
                  user: dict = Depends(_require(Permission.DELETE_SUBJECT))):
    """GDPR Article 17 – Right to Erasure.  Hard-deletes subject and all templates."""
    deleted = delete_subject(pseudo_id)
    log_event("GDPR_ERASURE", actor=user["sub"],
              details={"pseudo_id": pseudo_id, "deleted": deleted})
    if not deleted:
        raise HTTPException(status_code=404, detail="Subject not found")
    return {"status": "erased", "pseudo_id": pseudo_id}


@app.get("/audit/logs", tags=["Audit"])
def get_audit_logs(
    limit: int = 50,
    user: dict = Depends(_require(Permission.VIEW_LOGS)),
):
    """Return the last *limit* audit log entries (JSON lines)."""
    from config import LOG_FILE
    log_path = Path(LOG_FILE)
    if not log_path.exists():
        return {"logs": [], "count": 0}

    entries = []
    with open(log_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    log_event("VIEW_LOGS", actor=user["sub"],
              details={"entries_requested": limit, "total": len(entries)})
    return {"logs": entries[-limit:], "count": len(entries)}


# ── Dev entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host=API_HOST, port=API_PORT, reload=False)
