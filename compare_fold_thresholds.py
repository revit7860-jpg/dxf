#!/usr/bin/env python3
"""Compare automatiquement les seuils de plis photo sur une image.

Usage :
  python compare_fold_thresholds.py fauteuil.png --out-dir comparaison \
      --candidate-weak 0.35 --candidate-strong 0.70

Les deux variantes utilisent le même masque, la même echelle, le meme traceur,
la meme option de squelette et la meme limite de prolongation. Seuls les seuils
weak/strong changent, pour isoler leur effet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import png2dxf_gui as gui


BASELINE = {"weak_ratio": 0.25, "strong_ratio": 0.55}


def summarize(paths: list[np.ndarray], diameter: float) -> dict:
    lengths = [float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
               for path in paths if len(path) > 1]
    short_limit = 0.06 * diameter
    return {
        "path_count": len(paths),
        "total_length_px": round(sum(lengths), 2),
        "median_length_px": round(float(np.median(lengths)), 2) if lengths else 0.0,
        "short_paths_below_6pct_diameter": sum(length < short_limit for length in lengths),
        "short_path_ratio": round(
            sum(length < short_limit for length in lengths) / len(lengths), 4
        ) if lengths else 0.0,
        "longest_path_px": round(max(lengths, default=0.0), 2),
    }


def draw_overlay(image: np.ndarray, paths: list[np.ndarray], color: tuple[int, int, int]) -> np.ndarray:
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        canvas = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        canvas = image.copy()
    for path in paths:
        if len(path) < 2:
            continue
        pts = np.rint(path).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], False, color, 1, lineType=cv2.LINE_AA)
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="image photo à vectoriser")
    parser.add_argument("--out-dir", type=Path, default=Path("fold-threshold-comparison"),
                        help="dossier des overlays et du rapport JSON")
    parser.add_argument("--candidate-weak", type=float, default=0.35,
                        help="seuil faible candidat (défaut: 0.35; référence actuelle: 0.25)")
    parser.add_argument("--candidate-strong", type=float, default=0.70,
                        help="seuil fort candidat (défaut: 0.70; référence actuelle: 0.55)")
    parser.add_argument("--sigma", type=float, default=None,
                        help="échelle gaussienne en pixels; omis = échelle automatique")
    parser.add_argument("--min-len-ratio", type=float, default=0.06,
                        help="longueur minimale en fraction du diamètre, identique aux deux variantes")
    parser.add_argument("--no-continuous-prune", action="store_true",
                        help="ne pas appliquer l'élagage activé par la case Lignes continues")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.0 < args.candidate_weak < args.candidate_strong:
        raise SystemExit("Les seuils candidats doivent vérifier 0 < weak < strong.")
    if args.min_len_ratio < 0:
        raise SystemExit("--min-len-ratio doit être positif ou nul.")

    image = cv2.imread(str(args.image), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise SystemExit(f"Image impossible à lire : {args.image}")
    mask = gui.core.load_mask(image)

    # Reproduit la case GUI « Lignes continues » une seule fois, pour que les
    # variantes soient comparées à configuration identique.
    original_thin = gui.core.thin
    if not args.no_continuous_prune:
        gui.core.thin = lambda binary: gui.prune_redundant(gui._ORIG_THIN(binary))

    try:
        before_paths, diameter = gui.valley_paths(
            image, mask, sigma=args.sigma,
            weak_ratio=BASELINE["weak_ratio"],
            strong_ratio=BASELINE["strong_ratio"],
            min_len_ratio=args.min_len_ratio,
            max_extension_ratio=0.02,
            max_extension_px=12.0,
        )
        after_paths, diameter_after = gui.valley_paths(
            image, mask, sigma=args.sigma,
            weak_ratio=args.candidate_weak,
            strong_ratio=args.candidate_strong,
            min_len_ratio=args.min_len_ratio,
            max_extension_ratio=0.02,
            max_extension_px=12.0,
        )
    finally:
        gui.core.thin = original_thin

    args.out_dir.mkdir(parents=True, exist_ok=True)
    before_summary = summarize(before_paths, diameter)
    after_summary = summarize(after_paths, diameter_after)
    before_file = args.out_dir / "folds_before.png"
    after_file = args.out_dir / "folds_candidate.png"
    report_file = args.out_dir / "comparison.json"

    if not cv2.imwrite(str(before_file), draw_overlay(image, before_paths, (0, 190, 255))):
        raise SystemExit(f"Impossible d'écrire {before_file}")
    if not cv2.imwrite(str(after_file), draw_overlay(image, after_paths, (80, 230, 80))):
        raise SystemExit(f"Impossible d'écrire {after_file}")

    report = {
        "image": str(args.image),
        "method": "same image/mask/sigma/trace/pruning/extension; only weak and strong ratios differ",
        "shared": {
            "sigma_px": args.sigma if args.sigma is not None else "auto",
            "min_len_ratio": args.min_len_ratio,
            "max_extension_ratio": 0.02,
            "max_extension_px": 12.0,
            "continuous_prune": not args.no_continuous_prune,
        },
        "before": {**BASELINE, **before_summary},
        "candidate": {
            "weak_ratio": args.candidate_weak,
            "strong_ratio": args.candidate_strong,
            **after_summary,
        },
        "delta": {
            "path_count": after_summary["path_count"] - before_summary["path_count"],
            "total_length_px": round(after_summary["total_length_px"] - before_summary["total_length_px"], 2),
        },
        "artifacts": {
            "before_overlay": before_file.name,
            "candidate_overlay": after_file.name,
        },
    }
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nOverlays et rapport : {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
