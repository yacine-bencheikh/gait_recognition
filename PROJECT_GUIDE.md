# Gait recognition project — module guide & oral prep

This document describes each part of the codebase and lists questions a professor might ask, with concise answers you can adapt.

---

## 1. How the pieces fit together

```mermaid
flowchart LR
  subgraph data [Data]
    CASIA[CASIA-B silhouettes]
  end
  subgraph ml [ML core]
    Loader[data/loader]
    GEI[models/gei]
    PCA[models/feature_extractor]
    KNN[models/classifier]
  end
  subgraph sec [Security & compliance]
    Enc[security/encryption]
    DB[storage/database]
    Audit[audit/logger]
    JWT[security/auth]
    RBAC[security/rbac]
  end
  subgraph api [API]
    App[api/app FastAPI]
  end
  CASIA --> Loader
  Loader --> GEI
  GEI --> PCA
  PCA --> KNN
  KNN --> Enc
  Enc --> DB
  App --> JWT
  App --> RBAC
  App --> DB
  App --> Audit
```

- **`main.py`** runs the full offline pipeline: download data → load → GEI → PCA → KNN → metrics & bias → encrypt templates → SQLite → save `gait_model.pkl`.
- **`api/app.py`** exposes a **REST API** (JWT + RBAC) for auth, enroll, identify, audit, GDPR erasure. Identification uses the **pickled KNN + PCA**, not a separate search over only the DB (see Q&A).

---

## 2. File-by-file / module-by-module

| Location | Role |
|----------|------|
| **`config.py`** | Central settings: image size (128×128), view angle (`090`), gallery/probe sequence names, paths to model/DB/keys/logs, JWT and retention (`RETENTION_DAYS`). |
| **`main.py`** | End-to-end training/evaluation script: Kaggle CASIA-B download, logging, purge expired templates, evaluation plots, writes `gait_model.pkl`, optional `--api` to start Uvicorn. |
| **`data/loader.py`** | Finds CASIA root folder variants, loads silhouette PNGs per subject/sequence/view, resizes to 128×128, builds gallery/probe GEI matrices for ML. |
| **`models/gei.py`** | **Gait Energy Image**: temporal mean of silhouette frames → single 128×128 template per sequence. |
| **`models/feature_extractor.py`** | **PCA** on flattened GEIs: reduces dimension, `fit` on gallery, `transform` on probes. |
| **`models/classifier.py`** | **k-NN (k=1)** in PCA space: nearest gallery template → predicted identity label + Euclidean distance. |
| **`evaluation/metrics.py`** | Rank-1 accuracy, FAR/FRR (closed-set), genuine/impostor distances, EER, DET/ROC-style curves (matplotlib). |
| **`evaluation/bias_analysis.py`** | Accuracy by **walking condition** (nm-02, bg-01, cl-01) and by **subject**; flags large gaps (EU AI Act Art. 10 “data governance” angle). |
| **`security/encryption.py`** | **AES-256-GCM** for template blobs at rest; key in `security/keys/master.key`. |
| **`security/auth.py`** | **JWT** creation/verification (HS256, expiry from config). |
| **`security/rbac.py`** | **Roles** ADMIN / OPERATOR / AUDITOR and **permissions** (enroll, identify, view logs, delete subject, list subjects). |
| **`storage/database.py`** | **SQLite**: subjects + encrypted template rows, `delete_subject` for erasure, `purge_expired` for retention. |
| **`audit/logger.py`** | Append-only **JSONL** audit log with **HMAC-SHA256** signatures (`logs/audit.jsonl`), key in `security/keys/hmac.key`. |
| **`api/app.py`** | **FastAPI** app: `/health`, `/auth/token`, `/enroll`, `/identify`, `/subjects`, DELETE subject, `/audit/logs`. |
| **`demo_identify_from_folder.py`** | Helper: build GEI from a flat folder or `--data-root` + `--subject` + `--seq` (CASIA layout), local inference or optional HTTP `/identify`. |
| **`classification_evaluation.py`** | Older / standalone **notebook-style** PCA+KNN experiment (duplicates ideas from `main.py` + package modules). |
| **`load-gait-data.py`** | Older loader with **hard-coded Kaggle path**; superseded by `data/loader.py` + `main.py`. |
| **`feature-extraction.py`** | Standalone GEI + prep snippet; superseded by **`models/gei.py`** and **`data/loader.py`**. |

---

## 3. Data flow (one sentence each)

1. **Silhouettes** → sequence of 2D frames.  
2. **GEI** → one image per (subject, sequence).  
3. **Flatten** → 16 384-dim vector per GEI.  
4. **PCA** → train on gallery, transform probes.  
5. **k-NN** → nearest gallery vector = predicted ID.  
6. **Encrypt** gallery vectors for **SQLite**; **pickle** full model for API inference.

---

## 4. Professor questions — predicted Q & A

### A. Machine learning & gait

**Q: What is a GEI and why use it?**  
**A:** A *Gait Energy Image* is the pixel-wise average of all silhouette frames in one walking cycle/sequence. It collapses time into one fixed-size image, so we get a compact template that still encodes body shape and motion energy—standard in gait recognition before deep models.

**Q: Why PCA + k-NN instead of a deep CNN?**  
**A:** The project spec allows a simple to intermediate model; PCA reduces noise and dimensionality on high-dimensional flattened GEIs, and k-NN with k=1 is an interpretable baseline for closed-set identification. It runs on CPU and matches the “academic prototype” scope.

**Q: What is closed-set identification?**  
**A:** Every probe identity is guaranteed to exist in the gallery. Rank-1 accuracy is “top match equals true label.” Open-set (unknown persons) is harder and not the focus here.

**Q: What are FAR, FRR, EER?**  
**A:** *False acceptance* and *false rejection* rates; in this closed-set Rank-1 setting, a wrong match is both a rejection of the true class and an acceptance of a wrong one, so the simple FAR/FRR definitions in code align with error rate. *EER* is where FAR and FRR cross when varying a distance threshold on genuine vs impostor scores.

**Q: Why might accuracy drop for “bag” or “coat” sequences?**  
**A:** Appearance of the silhouette changes (occlusion, clothing), so the GEI drifts from the gallery “normal walk” template—**covariate shift**; bias analysis breaks this down by condition.

---

### B. Security, GDPR, architecture

**Q: How is data protected at rest?**  
**A:** Biometric template bytes are encrypted with **AES-256-GCM** before SQLite storage; the key is file-based in dev (`master.key`), with a note that production should use KMS/HSM.

**Q: What is the audit log for?**  
**A:** Traceability (AI Act / security): who enrolled, who identified, auth failures, etc. Lines are **HMAC-signed** to detect tampering.

**Q: How do you implement “access control”?**  
**A:** **JWT** proves identity; **RBAC** maps roles to permissions (e.g. only ADMIN can delete subjects for GDPR erasure).

**Q: What about TLS/HTTPS?**  
**A:** The spec mentions TLS in transit; this prototype runs **local HTTP**. For a report, state that production would terminate TLS (e.g. reverse proxy) and use proper secrets management.

**Q: What is pseudonymisation here?**  
**A:** Subjects are referred to by **`pseudo_id`** strings in the DB, not real names; the spec assumes civil identity is stored elsewhere.

---

### C. API & consistency

**Q: What does `/identify` actually compare against?**  
**A:** It loads **`gait_model.pkl`**, applies PCA + k-NN, and returns the **nearest gallery label from training**—same as offline evaluation. It does **not** re-rank against only rows inserted via `/enroll` unless you extend the code.

**Q: Then what is `/enroll` for?**  
**A:** It demonstrates **encrypted storage**, **consent flag**, and **audit**—GDPR-oriented API design. It is consistent with “secure processing” documentation even if identification logic stays tied to the trained KNN gallery.

**Q: Who can log in?**  
**A:** Demo users are hard-coded (`admin`, `operator`, `auditor`); there is no registration endpoint—acceptable for a prototype, not for production.

---

### D. EU AI Act & bias

**Q: Where do you address “bias”?**  
**A:** `evaluation/bias_analysis.py` reports accuracy by **walking condition** and by **subject** and highlights large gaps—relevant to **Article 10** (data governance) and proportionality discussions in the report.

**Q: Is this system “high-risk” under the AI Act?**  
**A:** Biometric identification can fall under **high-risk** categories in Annex III depending on use case (e.g. law enforcement / critical infrastructure). For coursework, you justify classification with your actual scope: academic, local, non-deployed prototype.

---

### E. Critical / “trap” questions

**Q: What are the main limitations?**  
**A:** CASIA-only pipeline; no live video; simple GEI+PCA+k-NN; small subject count in demos; HTTP not HTTPS; demo JWT users; `/identify` not fused with DB enrollments; possible bias across clothing/carrying conditions.

**Q: Could someone steal the database and recover biometrics?**  
**A:** They need the **encryption key** (`master.key`). Without it, blobs are not usable. Protecting the key file and OS access is part of deployment security.

**Q: Why SQLite not PostgreSQL + pgcrypto?**  
**A:** Spec suggested PostgreSQL; SQLite was chosen for simplicity in a local academic prototype—mention as explicit simplification in the report.

---

## 5. Quick commands (for demos)

```text
pip install -r requirements.txt
python main.py --no-plots
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Interactive docs: `http://127.0.0.1:8000/docs`

---

*Generated for the biometric gait recognition mini-project; align oral answers with your own report and team’s legal/compliance chapters.*
