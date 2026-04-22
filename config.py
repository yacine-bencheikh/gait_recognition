import os
from pathlib import Path

BASE_DIR = Path(__file__).parent

# ── Image / GEI ────────────────────────────────────────────
IMAGE_HEIGHT = 128
IMAGE_WIDTH  = 128
TARGET_VIEW_ANGLE = '090'
TARGET_SUBJECTS   = 10

GALLERY_SEQUENCES = ['nm-01']
PROBE_SEQUENCES   = ['nm-02', 'bg-01', 'cl-01']   # cl-01 loaded if present

# ── Model ──────────────────────────────────────────────────
PCA_COMPONENTS = 20
KNN_K          = 1
KNN_METRIC     = 'euclidean'
MODEL_SAVE_PATH = BASE_DIR / 'gait_model.pkl'

# ── Security ───────────────────────────────────────────────
KEYS_DIR        = BASE_DIR / 'security' / 'keys'
MASTER_KEY_PATH = KEYS_DIR / 'master.key'   # AES-256 key for template encryption
HMAC_KEY_PATH   = KEYS_DIR / 'hmac.key'     # HMAC-SHA256 key for log signing
JWT_SECRET      = os.environ.get('GAIT_JWT_SECRET',
                                 'gait-recog-dev-secret-change-in-prod-2024')
JWT_ALGORITHM   = 'HS256'
JWT_EXPIRY_HOURS = 1

# ── Storage ────────────────────────────────────────────────
STORAGE_DIR = BASE_DIR / 'storage'
DB_PATH     = STORAGE_DIR / 'biometric.db'

# ── Audit Logging ──────────────────────────────────────────
LOG_DIR  = BASE_DIR / 'logs'
LOG_FILE = LOG_DIR / 'audit.jsonl'

# ── API ────────────────────────────────────────────────────
API_HOST = '127.0.0.1'
API_PORT = 8000

# ── GDPR ───────────────────────────────────────────────────
RETENTION_DAYS = 365   # automatic purge after 1 year
