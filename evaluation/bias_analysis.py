"""
Bias analysis for the gait recognition model.

Analyses accuracy broken down by:
  1. Walking condition (sequence type): nm-02, bg-01, cl-01
  2. Subject identity

A large accuracy gap between conditions or subjects indicates potential
bias that must be reported under EU AI Act Article 10 (data governance).
"""

from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt


SEQ_LABELS = {
    'nm-01': 'Normal Walk (Gallery)',
    'nm-02': 'Normal Walk (Probe)',
    'bg-01': 'Carrying Bag',
    'cl-01': 'Wearing Coat',
}


# ── Analysis ──────────────────────────────────────────────────────────────────

def analyze_bias(y_true, y_pred, seq_probe: list) -> dict:
    """
    Compute accuracy by sequence type and by subject.

    Returns a dict with keys:
      by_sequence  : {seq_id: accuracy}
      by_subject   : {subject_id: accuracy}
      disparity    : {max_seq_gap, max_subj_gap, std_subj_accuracy}
    """
    # ── By sequence type ──
    seq_groups: dict = defaultdict(lambda: {'correct': 0, 'total': 0})
    for yt, yp, seq in zip(y_true, y_pred, seq_probe):
        seq_groups[seq]['total'] += 1
        if yt == yp:
            seq_groups[seq]['correct'] += 1

    by_sequence = {
        seq: d['correct'] / d['total']
        for seq, d in seq_groups.items()
        if d['total'] > 0
    }

    # ── By subject ──
    subj_groups: dict = defaultdict(lambda: {'correct': 0, 'total': 0})
    for yt, yp in zip(y_true, y_pred):
        subj_groups[yt]['total'] += 1
        if yt == yp:
            subj_groups[yt]['correct'] += 1

    by_subject = {
        s: d['correct'] / d['total']
        for s, d in subj_groups.items()
        if d['total'] > 0
    }

    # ── Disparity metrics ──
    seq_vals  = list(by_sequence.values())
    subj_vals = list(by_subject.values())
    disparity = {
        'max_seq_gap':        (max(seq_vals) - min(seq_vals)) if seq_vals  else 0.0,
        'max_subj_gap':       (max(subj_vals) - min(subj_vals)) if subj_vals else 0.0,
        'std_subj_accuracy':  float(np.std(subj_vals))           if subj_vals else 0.0,
    }

    return {'by_sequence': by_sequence,
            'by_subject':  by_subject,
            'disparity':   disparity}


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_bias_report(bias: dict) -> None:
    print("\n" + "=" * 55)
    print("  BIAS ANALYSIS REPORT  (EU AI Act – Article 10)")
    print("=" * 55)

    print("\n  Accuracy by Walking Condition:")
    for seq, acc in sorted(bias['by_sequence'].items()):
        label = SEQ_LABELS.get(seq, seq)
        bar   = '#' * int(acc * 20)
        print(f"    {seq} ({label:22s}): {acc * 100:5.1f}%  [{bar:<20}]")

    gap = bias['disparity']['max_seq_gap'] * 100
    print(f"\n  Max accuracy gap between conditions : {gap:.1f}%")
    if gap > 20:
        print("  [WARNING] Gap > 20% – potential condition-based bias detected.")

    print("\n  Accuracy by Subject:")
    for subj, acc in sorted(bias['by_subject'].items()):
        bar    = '#' * int(acc * 20)
        status = 'PERFECT' if acc == 1.0 else ('FAIL' if acc == 0.0 else 'PARTIAL')
        print(f"    Subject {subj}: {acc * 100:5.1f}%  [{bar:<20}]  {status}")

    std = bias['disparity']['std_subj_accuracy'] * 100
    subj_gap = bias['disparity']['max_subj_gap'] * 100
    print(f"\n  Subject accuracy std dev : {std:.1f}%")
    print(f"  Max subject accuracy gap : {subj_gap:.1f}%")
    if std > 15:
        print("  [WARNING] High per-subject variance – model may be biased toward")
        print("            certain gait styles. Review training data distribution.")
    print("=" * 55)


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_bias_analysis(bias: dict, save_path: str | None = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── By sequence ──
    seq_data = bias['by_sequence']
    seqs     = sorted(seq_data.keys())
    accs     = [seq_data[s] * 100 for s in seqs]
    labels   = [SEQ_LABELS.get(s, s) for s in seqs]
    colors   = ['#4CAF50' if a >= 80 else '#FF9800' if a >= 60 else '#F44336'
                for a in accs]

    bars = axes[0].bar(labels, accs, color=colors, edgecolor='black', alpha=0.85)
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel('Rank-1 Accuracy (%)')
    axes[0].set_title('Accuracy by Walking Condition')
    axes[0].axhline(np.mean(accs), color='gray', linestyle='--',
                    label=f'Mean {np.mean(accs):.1f}%')
    axes[0].legend()
    axes[0].tick_params(axis='x', rotation=15)
    for bar, acc in zip(bars, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 1, f'{acc:.1f}%',
                     ha='center', va='bottom', fontweight='bold', fontsize=9)

    # ── By subject ──
    subj_data = bias['by_subject']
    subjects  = sorted(subj_data.keys())
    s_accs    = [subj_data[s] * 100 for s in subjects]
    s_colors  = ['#4CAF50' if a == 100 else '#F44336' if a == 0 else '#FF9800'
                 for a in s_accs]

    bars2 = axes[1].bar(subjects, s_accs, color=s_colors, edgecolor='black', alpha=0.85)
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel('Rank-1 Accuracy (%)')
    axes[1].set_title('Accuracy by Subject Identity')
    axes[1].axhline(np.mean(s_accs), color='gray', linestyle='--',
                    label=f'Mean {np.mean(s_accs):.1f}%')
    axes[1].legend()
    axes[1].tick_params(axis='x', rotation=45)
    for bar, acc in zip(bars2, s_accs):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 1, f'{acc:.0f}%',
                     ha='center', va='bottom', fontsize=7)

    plt.suptitle('Bias Analysis – Gait Recognition (EU AI Act Art. 10)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Plot saved -> {save_path}")
    plt.show()
