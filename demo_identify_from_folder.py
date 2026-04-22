"""
Build a GEI from a folder of silhouette images and run the same identification
as POST /identify (KNN on the gallery saved in gait_model.pkl).

Expected images
---------------
- Grayscale silhouettes (CASIA-style), one file per frame, walking cycle.
- Sorted by filename (e.g. frame-001.png, frame-002.png, …).
- Any common extension: .png, .jpg, .jpeg, .bmp

Important
---------
- Identification only predicts among subjects that were in the training run of
  main.py (e.g. 001–005 if you used --subjects 5). IDs are CASIA folder names.
- API /enroll stores encrypted templates in SQLite; /identify does NOT search
  those — it uses the pickled KNN only.

Usage
-----
  # Single flat folder (any sequence you copied into one directory):
  python demo_identify_from_folder.py path/to/frames_folder

  # CASIA-style tree: root / subject / sequence / <view angle> / *.png
  # (view angle defaults to config TARGET_VIEW_ANGLE, usually 090)
  python demo_identify_from_folder.py --data-root D:/output --subject 001 --seq nm-02

  # List subject folders under a dataset root (see what IDs exist):
  python demo_identify_from_folder.py --data-root D:/output --list-subjects

Optional: call the live API instead of local inference
  python demo_identify_from_folder.py --data-root D:/output --subject 001 --seq nm-02 --api-url http://127.0.0.1:8000/identify --token YOUR_JWT
"""

from __future__ import annotations

import argparse
import base64
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

from config import IMAGE_HEIGHT, IMAGE_WIDTH, MODEL_SAVE_PATH, TARGET_VIEW_ANGLE
from models.gei import calculate_gei


def load_silhouette_folder(folder: Path) -> list[np.ndarray]:
    """Load frames like data/loader.py (float32 in [0, 1], size H×W)."""
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    frames: list[np.ndarray] = []
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  skip (unreadable): {p.name}", file=sys.stderr)
            continue
        resized = cv2.resize(
            img, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR
        )
        frames.append(resized.astype(np.float32) / 255.0)
    return frames


def gei_to_float32_bytes(gei_uint8: np.ndarray) -> bytes:
    """Match training / API: flattened GEI as float32 (same as main.py pipeline)."""
    flat = gei_uint8.astype(np.float32).ravel()
    if flat.size != IMAGE_HEIGHT * IMAGE_WIDTH:
        raise ValueError(f"Expected {IMAGE_HEIGHT * IMAGE_WIDTH} elements, got {flat.size}")
    return flat.tobytes()


def _list_subject_dirs(data_root: Path) -> list[str]:
    """Top-level numeric / 3-digit subject folder names, sorted."""
    if not data_root.is_dir():
        return []
    names: list[str] = []
    for p in data_root.iterdir():
        if not p.is_dir() or p.name.startswith("."):
            continue
        if p.name.isdigit() or (len(p.name) == 3 and p.name.isdigit()):
            names.append(p.name)
    return sorted(names, key=lambda x: int(x) if x.isdigit() else x)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Identify gait from a folder of silhouettes (flat dir or CASIA-style root)"
    )
    parser.add_argument(
        "folder",
        nargs="?",
        default=None,
        type=Path,
        help="Directory with one sequence of silhouettes (alternative: --data-root + --subject)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Dataset root like D:/output (subfolders = subject ids, then sequence, then view angle)",
    )
    parser.add_argument(
        "--subject",
        default="",
        help="Subject folder name under --data-root (e.g. 001). Required with --data-root unless listing.",
    )
    parser.add_argument(
        "--seq",
        "--sequence",
        dest="seq",
        default="nm-02",
        help="Sequence folder under subject (default nm-02). Examples: nm-02, bg-01, cl-01",
    )
    parser.add_argument(
        "--list-subjects",
        action="store_true",
        help="With --data-root: print subject folder names and exit",
    )
    parser.add_argument(
        "--api-url",
        default="",
        help="If set (e.g. http://127.0.0.1:8000/identify), POST GEI with Bearer token",
    )
    parser.add_argument(
        "--token",
        default="",
        help="JWT from POST /auth/token (required with --api-url)",
    )
    args = parser.parse_args()

    if args.list_subjects:
        if not args.data_root:
            print("ERROR: --list-subjects requires --data-root", file=sys.stderr)
            sys.exit(1)
        root = args.data_root.expanduser().resolve()
        subs = _list_subject_dirs(root)
        print(f"Subject folders under {root} ({len(subs)} found):")
        for s in subs:
            print(f"  {s}")
        print(f"\nView angle used by this script: {TARGET_VIEW_ANGLE}")
        print("Example: python demo_identify_from_folder.py --data-root ... --subject 001 --seq nm-02")
        return

    if args.data_root:
        if not args.subject:
            print("ERROR: --data-root requires --subject (or use --list-subjects)", file=sys.stderr)
            sys.exit(1)
        folder = (
            args.data_root.expanduser().resolve()
            / args.subject
            / args.seq
            / TARGET_VIEW_ANGLE
        )
        print(f"Resolved sequence folder: {folder}")
    elif args.folder is not None:
        folder = args.folder.expanduser().resolve()
    else:
        print(
            "ERROR: pass a path to one sequence folder, or use "
            "--data-root D:/output --subject 001 --seq nm-02",
            file=sys.stderr,
        )
        sys.exit(1)

    if not folder.is_dir():
        print(f"ERROR: not a directory: {folder}", file=sys.stderr)
        print(
            "  Expected CASIA layout: <root>/<subject>/<seq>/<view>/  e.g. …/001/nm-02/090",
            file=sys.stderr,
        )
        sys.exit(1)

    frames = load_silhouette_folder(folder)
    if len(frames) < 2:
        print(
            "ERROR: need at least 2 readable silhouette images. "
            "Use CASIA-style binary silhouettes, same as the training dataset.",
            file=sys.stderr,
        )
        sys.exit(1)

    gei = calculate_gei(frames)
    raw_bytes = gei_to_float32_bytes(gei)
    gei_b64 = base64.b64encode(raw_bytes).decode("ascii")

    print(f"Loaded {len(frames)} frames from {folder}")
    print(f"GEI shape {gei.shape}, vector length {len(raw_bytes) // 4}")

    if args.api_url:
        if not args.token:
            print("ERROR: --token is required when using --api-url", file=sys.stderr)
            sys.exit(1)
        try:
            import urllib.request
            import json
        except ImportError:
            print("ERROR: urllib not available", file=sys.stderr)
            sys.exit(1)

        body = json.dumps({"gei_b64": gei_b64}).encode("utf-8")
        req = urllib.request.Request(
            args.api_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {args.token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            out = json.loads(resp.read().decode())
        print("API response:", json.dumps(out, indent=2))
        return

    if not MODEL_SAVE_PATH.exists():
        print(f"ERROR: model not found: {MODEL_SAVE_PATH}. Run: python main.py", file=sys.stderr)
        sys.exit(1)

    with open(MODEL_SAVE_PATH, "rb") as f:
        model = pickle.load(f)

    probe = np.frombuffer(raw_bytes, dtype=np.float32).reshape(1, -1)
    probe_pca = model["extractor"].transform(probe)
    y_pred, dists, _ = model["classifier"].predict(probe_pca)

    print("--- Local inference (same logic as /identify) ---")
    print(f"  predicted_id : {y_pred[0]}")
    print(f"  distance     : {float(dists[0]):.4f}")
    print()
    print("Tip: train with --subjects 5 → only IDs 001–005 are in the KNN gallery.")
    print("  Use --data-root D:/output --subject 001 --seq nm-02 to point at one sequence.")


if __name__ == "__main__":
    main()
