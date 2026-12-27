"""Copy exported notebook artifacts into the server's weights directory.

This helper copies files only. It never imports or executes a notebook.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

if __package__:
    from .config import WEIGHTS_DIR
else:
    from config import WEIGHTS_DIR

DINO_V2_CHECKPOINT = Path(
    r"C:\Code1\preprocessed data\preprocessed data"
    r"\preprocessed_data\fusion\models\dinov2_12class_linear_classifier.pth"
)
DINO_V3_CHECKPOINT = Path(
    r"C:\Code1\preprocessed_data\dinov3_vits16_experiment"
    r"\finetune_adamw\feature_head\best_feature_head.pt"
)
DINO_V3_SCALER = Path(
    r"C:\Code1\preprocessed_data\dinov3_vits16_experiment"
    r"\models\dinov3_feature_scaler.joblib"
)
SIGLIP_EXPERIMENT_MODELS = Path(
    r"C:\Code1\preprocessed data\preprocessed data"
    r"\preprocessed_data\siglip2_experiment\models"
)


def copy_artifact(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Notebook export not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    print(f"Copied {source} -> {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    parser.add_argument("--dinov2-checkpoint", type=Path, default=DINO_V2_CHECKPOINT)
    parser.add_argument("--dinov3-checkpoint", type=Path, default=DINO_V3_CHECKPOINT)
    parser.add_argument("--dinov3-scaler", type=Path, default=DINO_V3_SCALER)
    parser.add_argument(
        "--siglip-classifier",
        type=Path,
        default=SIGLIP_EXPERIMENT_MODELS / "siglip2_logistic_classifier.joblib",
    )
    parser.add_argument(
        "--siglip-scaler",
        type=Path,
        default=SIGLIP_EXPERIMENT_MODELS / "siglip2_feature_scaler.joblib",
    )
    parser.add_argument(
        "--siglip-label-encoder",
        type=Path,
        default=SIGLIP_EXPERIMENT_MODELS / "siglip2_label_encoder.joblib",
    )
    parser.add_argument(
        "--skip-siglip",
        action="store_true",
        help="Copy DINO artifacts while SigLIP classifier exports are still pending.",
    )
    args = parser.parse_args()

    exports = [
        (args.dinov2_checkpoint, args.weights_dir / "dinov2_best.pth"),
        (args.dinov3_checkpoint, args.weights_dir / "dinov3_best.pt"),
        (
            args.dinov3_scaler,
            args.weights_dir / "dinov3_feature_scaler.joblib",
        ),
    ]
    if not args.skip_siglip:
        exports.extend(
            [
                (
                    args.siglip_classifier,
                    args.weights_dir / "siglip2_classifier.joblib",
                ),
                (args.siglip_scaler, args.weights_dir / "siglip2_scaler.joblib"),
                (
                    args.siglip_label_encoder,
                    args.weights_dir / "siglip2_label_encoder.joblib",
                ),
            ]
        )

    missing = [source for source, _ in exports if not source.is_file()]
    if missing:
        missing_list = "\n".join(f"  - {path}" for path in missing)
        raise SystemExit(
            "Required exported artifacts are missing; no files were copied:\n"
            f"{missing_list}\n"
            "Export them from the corresponding training notebook or pass the "
            "correct source paths."
        )

    for source, destination in exports:
        copy_artifact(source, destination)


if __name__ == "__main__":
    main()
