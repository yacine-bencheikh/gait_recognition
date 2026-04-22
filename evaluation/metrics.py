"""
Performance evaluation: Rank-1 accuracy, FAR, FRR, EER, DET curve.

Terminology
-----------
Genuine pair  : probe and gallery belong to the same subject
Impostor pair : probe and gallery belong to different subjects

For closed-set Rank-1 identification every error is simultaneously a
False Rejection (for the correct subject) and a False Acceptance (for
the predicted wrong subject), so FAR = FRR = error rate.

For EER we compute a full genuine/impostor distance distribution and
sweep a threshold to plot the Detection Error Trade-off (DET) curve.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.neighbors import NearestNeighbors


# ── Identification metrics ────────────────────────────────────────────────────

def rank1_accuracy(y_true, y_pred) -> float:
    return float(accuracy_score(y_true, y_pred))


def compute_far_frr(y_true, y_pred) -> tuple[float, float]:
    """
    Closed-set FAR and FRR from identification labels.
    Both equal the error rate in the closed-set Rank-1 scenario.
    """
    n = len(y_true)
    errors = sum(1 for a, p in zip(y_true, y_pred) if a != p)
    rate = errors / n
    return rate, rate    # FAR == FRR in closed-set identification


# ── Genuine / impostor score extraction ───────────────────────────────────────

def extract_genuine_impostor_scores(
    X_gallery_pca: np.ndarray,
    y_gallery: np.ndarray,
    X_probe_pca: np.ndarray,
    y_probe: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute pairwise Euclidean distances between every probe and every gallery
    template and split them into genuine vs impostor score arrays.
    """
    nn = NearestNeighbors(n_neighbors=len(y_gallery), metric='euclidean')
    nn.fit(X_gallery_pca)
    distances, indices = nn.kneighbors(X_probe_pca)

    genuine, impostor = [], []
    for probe_label, dists, idxs in zip(y_probe, distances, indices):
        for dist, idx in zip(dists, idxs):
            if probe_label == y_gallery[idx]:
                genuine.append(dist)
            else:
                impostor.append(dist)

    return np.array(genuine), np.array(impostor)


# ── EER and DET curve ─────────────────────────────────────────────────────────

def compute_eer_from_scores(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    n_thresholds: int = 500,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sweep a distance threshold and compute FAR / FRR at each point.
    Lower distance  ↔  better match  ->  accept if distance ≤ threshold.

    Returns:
        eer        : float – Equal Error Rate (where FAR ≈ FRR)
        far_curve  : ndarray (n_thresholds,)
        frr_curve  : ndarray (n_thresholds,)
        thresholds : ndarray (n_thresholds,)
    """
    all_scores = np.concatenate([genuine_scores, impostor_scores])
    thresholds = np.linspace(all_scores.min(), all_scores.max(), n_thresholds)

    far_curve = np.array([np.mean(impostor_scores <= t) for t in thresholds])
    frr_curve = np.array([np.mean(genuine_scores  >  t) for t in thresholds])

    eer_idx = int(np.argmin(np.abs(far_curve - frr_curve)))
    eer = float((far_curve[eer_idx] + frr_curve[eer_idx]) / 2)

    return eer, far_curve, frr_curve, thresholds


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_performance_report(accuracy: float, far: float,
                             frr: float, eer: float) -> None:
    print("\n" + "=" * 55)
    print("  PERFORMANCE EVALUATION REPORT")
    print("=" * 55)
    print(f"  Rank-1 Identification Accuracy : {accuracy * 100:6.2f}%")
    print(f"  False Acceptance Rate  (FAR)   : {far     * 100:6.2f}%")
    print(f"  False Rejection Rate   (FRR)   : {frr     * 100:6.2f}%")
    print(f"  Equal Error Rate       (EER)   : {eer     * 100:6.2f}%")
    print("=" * 55)


def print_detailed_results(y_probe, y_pred, distances, seq_probe) -> None:
    """Print a per-sample result table."""
    try:
        import pandas as pd
        rows = []
        for i, (actual, predicted, dist, seq) in enumerate(
                zip(y_probe, y_pred, distances, seq_probe)):
            rows.append({
                'Probe#':    i + 1,
                'ActualID':  actual,
                'Sequence':  seq,
                'PredID':    predicted,
                'Distance':  f"{dist:.4f}",
                'Result':    'CORRECT' if actual == predicted else 'WRONG',
            })
        df = pd.DataFrame(rows)
        print("\n  Per-Sample Results:")
        print(df.to_string(index=False))
    except ImportError:
        for i, (a, p, d, s) in enumerate(zip(y_probe, y_pred, distances, seq_probe)):
            status = 'OK' if a == p else 'FAIL'
            print(f"  [{i+1:2d}] {s}  actual={a}  pred={p}  dist={d:.4f}  {status}")


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_roc_det_curve(far_curve: np.ndarray, frr_curve: np.ndarray,
                       thresholds: np.ndarray, eer: float,
                       save_path: str | None = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── DET curve ──
    ax = axes[0]
    ax.plot(far_curve * 100, frr_curve * 100, 'b-', linewidth=2, label='DET')
    ax.scatter([eer * 100], [eer * 100], color='red', zorder=5,
               label=f'EER = {eer * 100:.2f}%')
    ax.set_xlabel('FAR (%)')
    ax.set_ylabel('FRR (%)')
    ax.set_title('Detection Error Trade-off (DET) Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── FAR / FRR vs threshold ──
    ax = axes[1]
    ax.plot(thresholds, far_curve * 100, 'r-', linewidth=2, label='FAR')
    ax.plot(thresholds, frr_curve * 100, 'b-', linewidth=2, label='FRR')
    eer_thresh = thresholds[int(np.argmin(np.abs(far_curve - frr_curve)))]
    ax.axvline(eer_thresh, color='gray', linestyle='--',
               label=f'EER threshold ≈ {eer_thresh:.1f}')
    ax.set_xlabel('Distance Threshold')
    ax.set_ylabel('Error Rate (%)')
    ax.set_title('FAR & FRR vs Distance Threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle('Biometric Performance – Gait Recognition', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Plot saved -> {save_path}")
    plt.show()
