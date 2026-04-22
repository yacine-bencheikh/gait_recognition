import os
import numpy as np
import cv2
from pathlib import Path

from config import (IMAGE_HEIGHT, IMAGE_WIDTH, TARGET_VIEW_ANGLE,
                    GALLERY_SEQUENCES, PROBE_SEQUENCES)
from models.gei import calculate_gei


# ── Dataset discovery ─────────────────────────────────────────────────────────

def find_data_root(base_path: str) -> str:
    """
    Locate the CASIA-B root folder that contains numbered subject sub-directories.

    Tries common variants that appear with the kagglehub download:
      <base>/output/   (most common)
      <base>/
      <base>/GaitDatasetB-silh/
    """
    p = Path(base_path)
    for candidate in [p / 'output', p, p / 'GaitDatasetB-silh']:
        if not candidate.exists():
            continue
        subdirs = [d for d in candidate.iterdir() if d.is_dir()]
        if any(d.name.isdigit() or (len(d.name) == 3 and d.name.isdigit())
               for d in subdirs):
            return str(candidate)
    return base_path   # fallback – let the caller surface the error


# ── Silhouette loading ────────────────────────────────────────────────────────

def load_gait_data(root_dir: str, target_subjects: int = 10) -> dict:
    """
    Load pre-extracted silhouette frames from the CASIA-B folder structure::

        <root>/<subject_id>/<seq_id>/<view_angle>/<subject_id>-<seq_id>-<view>-<frame>.png

    Only subjects that have at least one gallery sequence AND one probe sequence
    are included.  Sequences listed in PROBE_SEQUENCES that are absent on disk
    are silently skipped (cl-01 is often missing for older subsets).

    Args:
        root_dir: Path returned by find_data_root().
        target_subjects: Maximum number of subjects to load.

    Returns:
        gait_data: {subject_id: {seq_id: [float32 frames in [0,1]]}}
    """
    root_dir = find_data_root(root_dir)
    gait_data: dict = {}

    if not os.path.exists(root_dir):
        print(f"  ERROR: directory not found: {root_dir}")
        return {}

    wanted_sequences = GALLERY_SEQUENCES + PROBE_SEQUENCES
    subject_count = 0

    for subject_id in sorted(os.listdir(root_dir)):
        if subject_count >= target_subjects:
            break

        subject_path = os.path.join(root_dir, subject_id)
        if not os.path.isdir(subject_path) or subject_id.startswith('.'):
            continue

        subject_data: dict = {}

        for seq_id in wanted_sequences:
            view_path = os.path.join(subject_path, seq_id, TARGET_VIEW_ANGLE)
            if not os.path.isdir(view_path):
                continue

            frames = []
            for fname in sorted(os.listdir(view_path)):
                if not fname.endswith('.png'):
                    continue
                img = cv2.imread(os.path.join(view_path, fname),
                                 cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    resized = cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT),
                                        interpolation=cv2.INTER_LINEAR)
                    frames.append(resized.astype(np.float32) / 255.0)

            if frames:
                subject_data[seq_id] = frames

        has_gallery = any(s in subject_data for s in GALLERY_SEQUENCES)
        has_probe   = any(s in subject_data for s in PROBE_SEQUENCES)

        if has_gallery and has_probe:
            gait_data[subject_id] = subject_data
            subject_count += 1

    return gait_data


# ── GEI preparation ───────────────────────────────────────────────────────────

def prepare_ml_sets(gait_data: dict) -> tuple:
    """
    Compute one GEI per (subject, sequence) and split into gallery / probe sets.

    Returns:
        X_gallery  : ndarray (n_gallery, H*W)  – flattened GEI feature vectors
        y_gallery  : ndarray (n_gallery,)       – subject labels
        X_probe    : ndarray (n_probe,   H*W)
        y_probe    : ndarray (n_probe,)
        seq_probe  : list[str]                  – sequence type per probe sample
    """
    X_gallery, y_gallery = [], []
    X_probe, y_probe, seq_probe = [], [], []

    for subject_id, sequences in gait_data.items():
        # Gallery
        for seq_id in GALLERY_SEQUENCES:
            if seq_id in sequences:
                gei = calculate_gei(sequences[seq_id])
                X_gallery.append(gei.flatten())
                y_gallery.append(subject_id)

        # Probe
        for seq_id in PROBE_SEQUENCES:
            if seq_id in sequences:
                gei = calculate_gei(sequences[seq_id])
                X_probe.append(gei.flatten())
                y_probe.append(subject_id)
                seq_probe.append(seq_id)

    return (
        np.array(X_gallery, dtype=np.float32), np.array(y_gallery),
        np.array(X_probe,   dtype=np.float32), np.array(y_probe),
        seq_probe,
    )
