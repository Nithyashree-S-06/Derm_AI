import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
METADATA_DIR = BACKEND_DIR / "metadata"
WEIGHTS_DIR = Path(
    os.environ.get("DERMAI_WEIGHTS_DIR", str(BACKEND_DIR / "weights"))
).expanduser()
TORCH_CACHE_DIR = Path(
    os.environ.get("TORCH_HOME", str(Path.home() / ".cache" / "torch"))
).expanduser()

# Source notebooks are documented here for provenance only; the server never executes them.
# DINO V2 notebook: r"C:\Code1\preprocessed data\preprocessed data\preprocessed_data\processed_images\DINOv2_Skin_Disease_Classification.ipynb"
# DINO V3 notebook: r"C:\Code1\preprocessed data\preprocessed data\preprocessed_data\processed_images\DINOv3_ViT_S16_Skin_Disease_Classification.ipynb"
# SigLIP V2 notebook: r"C:\Code1\SigLIP2_Skin_Disease_Classification.ipynb"
MODEL_NOTEBOOK_PATHS = {
    "dinov2": r"C:\Code1\preprocessed data\preprocessed data\preprocessed_data\processed_images\DINOv2_Skin_Disease_Classification.ipynb",
    "dinov3": r"C:\Code1\preprocessed data\preprocessed data\preprocessed_data\processed_images\DINOv3_ViT_S16_Skin_Disease_Classification.ipynb",
    "siglipv2": r"C:\Code1\SigLIP2_Skin_Disease_Classification.ipynb",
}

CLASS_IDENTIFIER_ALIASES_PATH = METADATA_DIR / "class_identifier_aliases.json"
TRAINING_METADATA_PATH = METADATA_DIR / "training_metadata.json"
VALIDATION_CALIBRATION_PATH = METADATA_DIR / "validation_calibration.json"

# Each entry maps a notebook to exported runtime assets; never load or run the notebook itself.
MODEL_CONFIG = {
    "dinov2": {
        "name": "DINO V2",
        "notebook_path": r"C:\Code1\preprocessed data\preprocessed data\preprocessed_data\processed_images\DINOv2_Skin_Disease_Classification.ipynb",
        "checkpoint_path": WEIGHTS_DIR / "dinov2_best.pth",
        "backbone_repo_path": Path(
            os.environ.get(
                "DINOV2_REPO_PATH",
                str(TORCH_CACHE_DIR / "hub" / "facebookresearch_dinov2_main"),
            )
        ).expanduser(),
        "backbone_checkpoint_path": Path(
            os.environ.get(
                "DINOV2_CHECKPOINT_PATH",
                str(TORCH_CACHE_DIR / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"),
            )
        ).expanduser(),
        "calibration_path": VALIDATION_CALIBRATION_PATH,
        "training_metadata_path": TRAINING_METADATA_PATH,
    },
    "dinov3": {
        "name": "DINO V3",
        "notebook_path": r"C:\Code1\preprocessed data\preprocessed data\preprocessed_data\processed_images\DINOv3_ViT_S16_Skin_Disease_Classification.ipynb",
        "checkpoint_path": WEIGHTS_DIR / "dinov3_best.pt",
        "scaler_path": WEIGHTS_DIR / "dinov3_feature_scaler.joblib",
        "backbone_id": os.environ.get(
            "DINOV3_BACKBONE_ID", "facebook/dinov3-vits16-pretrain-lvd1689m"
        ),
        "head_variant": "feature_head_v1",
        "calibration_path": VALIDATION_CALIBRATION_PATH,
        "training_metadata_path": TRAINING_METADATA_PATH,
    },
    "siglipv2": {
        "name": "SigLIP V2",
        "notebook_path": r"C:\Code1\SigLIP2_Skin_Disease_Classification.ipynb",
        "backbone_path": Path(
            os.environ.get("SIGLIP_BACKBONE_PATH", r"C:\Code1\models\siglip2")
        ).expanduser(),
        "classifier_path": WEIGHTS_DIR / "siglip2_classifier.joblib",
        "scaler_path": WEIGHTS_DIR / "siglip2_scaler.joblib",
        "label_encoder_path": WEIGHTS_DIR / "siglip2_label_encoder.joblib",
        "calibration_path": VALIDATION_CALIBRATION_PATH,
        "training_metadata_path": TRAINING_METADATA_PATH,
    },
}

_cors_env = os.environ.get("DERMAI_CORS_ORIGINS")
CORS_ORIGINS = (
    [origin.strip() for origin in _cors_env.split(",") if origin.strip()]
    if _cors_env
    else ["http://localhost:5173", "http://127.0.0.1:5173"]
)

MAX_IMAGE_BYTES = 15 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
