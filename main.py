"""
main.py – Biometric Gait Recognition System
============================================
GDPR & EU AI Act Compliant Prototype  |  CASIA-B Dataset

Pipeline
--------
  1  Download CASIA-B via kagglehub
  2  Load silhouette frames and compute GEI features
  3  Split into gallery (nm-01) and probe (nm-02, bg-01, cl-01) sets
  4  Reduce dimensionality with PCA
  5  Train Rank-1 KNN classifier
  6  Evaluate: accuracy, FAR, FRR, EER, DET curve
  7  Bias analysis (by condition, by subject)
  8  Encrypt and store gallery templates in SQLite (AES-256-GCM)
  9  Save model artefact for the FastAPI server
 10  Optionally start the API  (--api flag)

Usage
-----
  python main.py                       # 10 subjects, 20 PCA components
  python main.py --subjects 20 --pca 30
  python main.py --no-plots            # skip matplotlib windows
  python main.py --api                 # start API after training
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np


# ── Helpers ───────────────────────────────────────────────────────────────────

def _banner(step: int, total: int, msg: str) -> None:
    print(f"\n[{step}/{total}] {msg}")


def _plot_matching_results(X_probe, X_gallery, y_probe, y_pred,
                           indices, H, W, max_show=12,
                           save_path=None) -> None:
    import matplotlib.pyplot as plt

    n = min(max_show, len(X_probe))
    fig, axes = plt.subplots(n, 2, figsize=(8, 3 * n))
    if n == 1:
        axes = [axes]

    for i in range(n):
        probe_gei = X_probe[i].reshape(H, W)
        match_gei = X_gallery[indices[i][0]].reshape(H, W)
        correct   = y_probe[i] == y_pred[i]
        color     = 'green' if correct else 'red'
        status    = 'CORRECT' if correct else 'WRONG'

        axes[i][0].imshow(probe_gei, cmap='gray')
        axes[i][0].set_title(f"PROBE: Subject {y_probe[i]}", fontsize=9)
        axes[i][0].axis('off')

        axes[i][1].imshow(match_gei, cmap='gray')
        axes[i][1].set_title(f"MATCH -> {y_pred[i]}  [{status}]",
                             fontsize=9, color=color)
        axes[i][1].axis('off')

    plt.suptitle(f'Probe vs Gallery Matching Results (first {n})',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Plot saved -> {save_path}")
    plt.show()


def _plot_geis(X_gallery, y_gallery, X_probe, y_probe, seq_probe,
               H, W, save_path=None) -> None:
    """Visualise one GEI per subject (gallery + first 2 probes)."""
    import matplotlib.pyplot as plt

    subjects = list(dict.fromkeys(y_gallery))   # ordered unique subjects
    n = min(len(subjects), 5)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.5 * n))
    if n == 1:
        axes = [axes]

    seq_types = sorted(set(seq_probe))[:2]   # up to 2 probe conditions

    for row, subj in enumerate(subjects[:n]):
        gal_idx = np.where(y_gallery == subj)[0]
        axes[row][0].imshow(X_gallery[gal_idx[0]].reshape(H, W), cmap='gray')
        axes[row][0].set_title(f"Sub {subj}  nm-01 (gallery)", fontsize=8)
        axes[row][0].axis('off')

        prob_idxs = [i for i, y in enumerate(y_probe) if y == subj]
        for col, pidx in zip([1, 2], prob_idxs[:2]):
            axes[row][col].imshow(X_probe[pidx].reshape(H, W), cmap='gray')
            axes[row][col].set_title(
                f"Sub {subj}  {seq_probe[pidx]} (probe)", fontsize=8)
            axes[row][col].axis('off')

    plt.suptitle('Sample GEIs: Gallery and Probe', fontsize=12, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Plot saved -> {save_path}")
    plt.show()


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description='Gait Recognition Pipeline')
    parser.add_argument('--subjects', type=int, default=10,
                        help='Number of subjects to load (default 10)')
    parser.add_argument('--pca', type=int, default=20,
                        help='PCA components (default 20)')
    parser.add_argument('--api', action='store_true',
                        help='Start the FastAPI server after training')
    parser.add_argument('--no-plots', action='store_true',
                        help='Skip all matplotlib visualisations')
    args = parser.parse_args()

    TOTAL_STEPS = 9

    print("=" * 60)
    print("  BIOMETRIC GAIT RECOGNITION SYSTEM")
    print("  GDPR & EU AI Act Compliant Academic Prototype")
    print("=" * 60)

    # ── Imports (deferred to avoid slow startup) ──────────────
    from config import IMAGE_HEIGHT, IMAGE_WIDTH, MODEL_SAVE_PATH, LOG_DIR, DB_PATH
    from audit.logger import log_event, verify_log_integrity
    from storage.database import init_db, purge_expired

    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    init_db()
    purged = purge_expired()
    if purged:
        print(f"  [GDPR] Purged {purged} expired template(s).")
    log_event('SYSTEM_START', details={'subjects': args.subjects, 'pca': args.pca})

    # ── 1  Download dataset ───────────────────────────────────
    _banner(1, TOTAL_STEPS, "Downloading CASIA-B via kagglehub …")
    try:
        import kagglehub
        dataset_path = kagglehub.dataset_download("trnquanghuyn/casia-b")
        print(f"  Dataset path : {dataset_path}")
        log_event('DATASET_DOWNLOADED', details={'path': str(dataset_path)})
    except Exception as exc:
        print(f"  ERROR: {exc}")
        print("  Ensure kagglehub is installed (`pip install kagglehub`) and")
        print("  Kaggle API credentials are configured (~/.kaggle/kaggle.json).")
        sys.exit(1)

    # ── 2  Load silhouettes ───────────────────────────────────
    _banner(2, TOTAL_STEPS, f"Loading gait data ({args.subjects} subjects) …")
    from data.loader import load_gait_data, find_data_root
    data_root = find_data_root(str(dataset_path))
    print(f"  Data root    : {data_root}")

    gait_data = load_gait_data(data_root, target_subjects=args.subjects)
    if not gait_data:
        print("  ERROR: No subjects loaded. Check dataset structure.")
        sys.exit(1)
    print(f"  Subjects loaded : {len(gait_data)}")
    log_event('DATA_LOADED', details={'n_subjects': len(gait_data)})

    # ── 3  GEI computation & gallery / probe split ────────────
    _banner(3, TOTAL_STEPS, "Computing GEI feature vectors …")
    from data.loader import prepare_ml_sets
    X_gallery, y_gallery, X_probe, y_probe, seq_probe = prepare_ml_sets(gait_data)
    print(f"  Gallery : {X_gallery.shape[0]} templates  shape={X_gallery.shape}")
    print(f"  Probe   : {X_probe.shape[0]}  samples    shape={X_probe.shape}")
    seq_counts = {s: seq_probe.count(s) for s in sorted(set(seq_probe))}
    print(f"  Probe sequences : {seq_counts}")

    # ── 4  PCA ────────────────────────────────────────────────
    _banner(4, TOTAL_STEPS, f"Applying PCA (n_components={args.pca}) …")
    from models.feature_extractor import GaitFeatureExtractor
    extractor       = GaitFeatureExtractor(n_components=args.pca)
    X_gallery_pca   = extractor.fit_transform(X_gallery)
    X_probe_pca     = extractor.transform(X_probe)
    print(f"  Explained variance : {extractor.explained_variance() * 100:.1f}%")
    print(f"  Dimensions         : {X_gallery.shape[1]} -> {X_gallery_pca.shape[1]}")

    # ── 5  Train KNN ──────────────────────────────────────────
    _banner(5, TOTAL_STEPS, "Training Rank-1 KNN classifier …")
    from models.classifier import GaitClassifier
    classifier = GaitClassifier()
    classifier.fit(X_gallery_pca, y_gallery)
    print("  KNN (k=1, euclidean) fitted on gallery.")

    # ── 6  Evaluate ───────────────────────────────────────────
    _banner(6, TOTAL_STEPS, "Evaluating performance …")
    from evaluation.metrics import (
        rank1_accuracy, compute_far_frr,
        extract_genuine_impostor_scores, compute_eer_from_scores,
        print_performance_report, print_detailed_results, plot_roc_det_curve,
    )

    y_pred, distances, indices = classifier.predict(X_probe_pca)
    accuracy = rank1_accuracy(y_probe, y_pred)
    far, frr = compute_far_frr(y_probe, y_pred)

    genuine_scores, impostor_scores = extract_genuine_impostor_scores(
        X_gallery_pca, y_gallery, X_probe_pca, y_probe,
    )
    eer, far_curve, frr_curve, thresholds = compute_eer_from_scores(
        genuine_scores, impostor_scores,
    )

    print_performance_report(accuracy, far, frr, eer)
    print_detailed_results(y_probe, y_pred, distances, seq_probe)

    log_event('MODEL_EVALUATED', details={
        'accuracy': round(float(accuracy), 4),
        'far':      round(float(far), 4),
        'frr':      round(float(frr), 4),
        'eer':      round(float(eer), 4),
    })

    # ── 7  Bias analysis ──────────────────────────────────────
    _banner(7, TOTAL_STEPS, "Performing bias analysis (EU AI Act Art. 10) …")
    from evaluation.bias_analysis import analyze_bias, print_bias_report, plot_bias_analysis
    bias = analyze_bias(y_probe, y_pred, seq_probe)
    print_bias_report(bias)

    # ── 8  Encrypt and store templates ────────────────────────
    _banner(8, TOTAL_STEPS, "Encrypting and storing gallery templates (AES-256-GCM) …")
    from security.encryption import load_or_create_key, encrypt_template
    from storage.database import enroll_subject, store_template

    enc_key = load_or_create_key()
    for subject_id, feat_vec in zip(y_gallery, X_gallery):
        enroll_subject(subject_id)
        blob = encrypt_template(feat_vec.astype(np.float32).tobytes(), enc_key)
        store_template(subject_id, 'nm-01', blob)
    print(f"  Stored {len(y_gallery)} encrypted templates in {Path(DB_PATH).name}.")
    log_event('TEMPLATES_STORED', details={'count': int(len(y_gallery))})

    # ── 9  Save model ─────────────────────────────────────────
    _banner(9, TOTAL_STEPS, "Saving model artefact …")
    model_data = {
        'extractor':  extractor,
        'classifier': classifier,
        'y_gallery':  y_gallery,
        'X_gallery':  X_gallery,   # raw (pre-PCA) for visualisation
    }
    Path(MODEL_SAVE_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_SAVE_PATH, 'wb') as f:
        pickle.dump(model_data, f)
    print(f"  Model saved -> {MODEL_SAVE_PATH}")

    # ── Log integrity check ───────────────────────────────────
    valid, tampered = verify_log_integrity()
    print(f"\n  [audit] Log integrity: {valid} valid, {tampered} tampered entries.")

    # ── Visualisations ────────────────────────────────────────
    if not args.no_plots:
        plots_dir = Path('plots')
        plots_dir.mkdir(exist_ok=True)

        _plot_geis(X_gallery, y_gallery, X_probe, y_probe, seq_probe,
                   IMAGE_HEIGHT, IMAGE_WIDTH,
                   save_path=str(plots_dir / 'gei_samples.png'))

        plot_roc_det_curve(far_curve, frr_curve, thresholds, eer,
                           save_path=str(plots_dir / 'det_curve.png'))

        plot_bias_analysis(bias,
                           save_path=str(plots_dir / 'bias_analysis.png'))

        _plot_matching_results(X_probe, X_gallery, y_probe, y_pred,
                               indices, IMAGE_HEIGHT, IMAGE_WIDTH,
                               save_path=str(plots_dir / 'matching_results.png'))

    # ── Done ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print(f"  Accuracy : {accuracy * 100:.2f}%   EER : {eer * 100:.2f}%")
    print("=" * 60)

    if args.api:
        print("\n  Starting FastAPI server on http://127.0.0.1:8000 …")
        print("  API docs : http://127.0.0.1:8000/docs")
        import uvicorn
        from api.app import app
        uvicorn.run(app, host='127.0.0.1', port=8000)


if __name__ == '__main__':
    main()
