"""Load and validate exported model artifacts once at backend startup."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image

if __package__:
    from .config import (
        CLASS_IDENTIFIER_ALIASES_PATH,
        MODEL_CONFIG,
        MODEL_NOTEBOOK_PATHS,
    )
else:
    from config import (
        CLASS_IDENTIFIER_ALIASES_PATH,
        MODEL_CONFIG,
        MODEL_NOTEBOOK_PATHS,
    )

logger = logging.getLogger(__name__)
Predictor = Callable[[Image.Image], list[float]]

_TOP_PREDICTIONS = 3


class ModelNotLoadedError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadedPredictor:
    predict: Predictor
    class_names: tuple[str, ...]
    model_version: str
    preprocessing: str


@dataclass
class ModelRuntime:
    model_id: str
    name: str
    notebook_path: str
    artifact_paths: list[str]
    predictor: Predictor | None = None
    class_names: tuple[str, ...] = ()
    class_identifiers: tuple[str, ...] = ()
    class_mapping_id: str | None = None
    class_mapping_verified: bool = False
    confidence_threshold: float = 0.0
    model_version: str | None = None
    preprocessing: str | None = None
    training_metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    _inference_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def loaded(self) -> bool:
        return self.predictor is not None and self.class_mapping_verified

    def health(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "loaded": self.loaded,
            "status": "online" if self.loaded else "offline",
            "notebook_path": self.notebook_path,
            "artifact_paths": self.artifact_paths,
            "class_count": len(self.class_names),
            "classes": list(self.class_names),
            "class_mapping_verified": self.class_mapping_verified,
            "class_mapping_id": self.class_mapping_id,
            "confidence_threshold": round(self.confidence_threshold * 100, 1),
            "model_version": self.model_version,
            "preprocessing": self.preprocessing,
            "dataset_directory": self.training_metadata.get("dataset_directory"),
            "image_directory": self.training_metadata.get("image_directory"),
            "split_configuration": self.training_metadata.get("split_configuration"),
            "architecture": self.training_metadata.get("architecture"),
            "class_mapping_source": self.training_metadata.get("class_mapping_source"),
            "input_dimensions": self.training_metadata.get("input_dimensions"),
            "error": self.error,
        }

    def predict(self, image: Image.Image) -> dict[str, Any]:
        if not self.loaded or self.predictor is None:
            raise ModelNotLoadedError(self.error or f"{self.name} is not loaded.")

        with self._inference_lock:
            started = time.perf_counter()
            probabilities = self.predictor(image)
            latency_ms = max(0, round((time.perf_counter() - started) * 1000))

        if len(probabilities) != len(self.class_names):
            raise ValueError(
                f"{self.name} returned {len(probabilities)} scores for "
                f"{len(self.class_names)} classes."
            )
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in probabilities):
            raise ValueError(f"{self.name} returned invalid class probabilities.")
        if not math.isclose(sum(probabilities), 1.0, rel_tol=1e-3, abs_tol=1e-3):
            raise ValueError(f"{self.name} probabilities do not sum to one.")

        ranked = sorted(
            range(len(probabilities)),
            key=probabilities.__getitem__,
            reverse=True,
        )
        predicted_index = ranked[0]
        confidence = probabilities[predicted_index]
        accepted = confidence >= self.confidence_threshold
        top_predictions = [
            {
                "disease": self.class_names[index],
                "disease_id": self.class_identifiers[index],
                "class_index": index,
                "confidence": round(probabilities[index] * 100, 1),
            }
            for index in ranked[:_TOP_PREDICTIONS]
        ]

        return {
            "model": self.name,
            "disease": self.class_names[predicted_index] if accepted else None,
            "disease_id": self.class_identifiers[predicted_index] if accepted else None,
            "confidence": round(confidence * 100, 1),
            "confidence_threshold": round(self.confidence_threshold * 100, 1),
            "latency_ms": latency_ms,
            "status": "complete" if accepted else "review_required",
            "predicted_class_index": predicted_index,
            "top_predictions": top_predictions,
            "model_version": self.model_version,
            "class_mapping_verified": self.class_mapping_verified,
            "class_mapping_id": self.class_mapping_id,
        }


def load_models() -> dict[str, ModelRuntime]:
    """Load each model independently so one unavailable artifact doesn't block others."""
    runtimes: dict[str, ModelRuntime] = {}
    for model_id, config in MODEL_CONFIG.items():
        runtime = ModelRuntime(
            model_id=model_id,
            name=str(config["name"]),
            notebook_path=MODEL_NOTEBOOK_PATHS[model_id],
            artifact_paths=_artifact_paths(model_id, config),
        )
        try:
            threshold = _load_confidence_threshold(
                Path(config["calibration_path"]), model_id
            )
            aliases = _load_class_aliases(CLASS_IDENTIFIER_ALIASES_PATH)
            training_metadata = _load_training_metadata(
                Path(config["training_metadata_path"]), model_id
            )
            if training_metadata["notebook_path"] != MODEL_NOTEBOOK_PATHS[model_id]:
                raise ValueError(f"{model_id} notebook provenance does not match config.")
            loaded = _load_predictor(model_id, config, training_metadata)
            if loaded.class_names != training_metadata["class_names"]:
                raise ValueError(
                    f"{model_id} trained class mapping does not match its verified metadata."
                )
            if loaded.preprocessing != training_metadata["inference_preprocessing"]:
                raise ValueError(
                    f"{model_id} inference preprocessing does not match notebook metadata."
                )
            identifiers = tuple(_class_identifier(name, aliases) for name in loaded.class_names)
            if len(set(identifiers)) != len(identifiers):
                raise ValueError(
                    f"{model_id} class aliases collapse distinct trained classes."
                )

            runtime.predictor = loaded.predict
            runtime.class_names = loaded.class_names
            runtime.class_identifiers = identifiers
            runtime.class_mapping_id = _mapping_id(identifiers)
            runtime.class_mapping_verified = True
            runtime.confidence_threshold = threshold
            runtime.model_version = loaded.model_version
            runtime.preprocessing = loaded.preprocessing
            runtime.training_metadata = training_metadata
        except Exception as error:
            runtime.error = f"{type(error).__name__}: {error}"
            logger.exception("Could not load %s from exported artifacts.", model_id)
        runtimes[model_id] = runtime
    return runtimes


def _artifact_paths(model_id: str, config: dict[str, Any]) -> list[str]:
    keys = {
        "dinov2": ("checkpoint_path", "backbone_repo_path", "backbone_checkpoint_path"),
        "dinov3": ("checkpoint_path", "scaler_path"),
        "siglipv2": (
            "backbone_path",
            "classifier_path",
            "scaler_path",
            "label_encoder_path",
        ),
    }[model_id]
    return [str(Path(config[key])) for key in keys]


def _load_confidence_threshold(path: Path, model_id: str) -> float:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    target_accuracy = metadata.get("target_selective_accuracy")
    calibration = metadata.get("models", {}).get(model_id)
    if (
        isinstance(target_accuracy, bool)
        or not isinstance(target_accuracy, (int, float))
        or not math.isfinite(target_accuracy)
        or not 0 < target_accuracy < 1
        or not isinstance(calibration, dict)
    ):
        raise ValueError(f"Invalid validation calibration metadata for {model_id}.")

    threshold = calibration.get("threshold")
    retained_accuracy = calibration.get("retained_accuracy")
    validation_samples = calibration.get("validation_samples")
    retained_samples = calibration.get("retained_samples")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or isinstance(retained_accuracy, bool)
        or not isinstance(retained_accuracy, (int, float))
        or not math.isfinite(retained_accuracy)
        or not 0 < retained_accuracy <= 1
        or isinstance(validation_samples, bool)
        or not isinstance(validation_samples, int)
        or isinstance(retained_samples, bool)
        or not isinstance(retained_samples, int)
        or validation_samples < 1
        or retained_samples < 1
        or retained_samples > validation_samples
        or retained_accuracy < target_accuracy
    ):
        raise ValueError(f"Invalid validation threshold metadata for {model_id}.")
    if not math.isfinite(threshold):
        raise ValueError(f"Invalid validation threshold for {model_id}.")
    if not 0 < threshold < 1:
        raise ValueError(f"Validation threshold for {model_id} must be between 0 and 1.")
    return float(threshold)


def _load_class_aliases(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    aliases = payload.get("aliases")
    if not isinstance(aliases, dict) or any(
        not isinstance(key, str)
        or not key.strip()
        or not isinstance(value, str)
        or not value.strip()
        for key, value in aliases.items()
    ):
        raise ValueError(f"Invalid class identifier aliases in {path}.")
    return aliases


def _load_training_metadata(path: Path, model_id: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metadata = payload.get("models", {}).get(model_id)
    if not isinstance(metadata, dict):
        raise ValueError(f"Training metadata for {model_id} is missing.")
    required_text = (
        "notebook_path",
        "dataset_directory",
        "image_directory",
        "split_configuration",
        "architecture",
        "class_mapping_source",
        "inference_preprocessing",
    )
    if any(not isinstance(metadata.get(key), str) for key in required_text):
        raise ValueError(f"Training metadata for {model_id} is incomplete.")
    input_dimensions = metadata.get("input_dimensions")
    if (
        not isinstance(input_dimensions, dict)
        or any(
            isinstance(input_dimensions.get(key), bool)
            or not isinstance(input_dimensions.get(key), int)
            or input_dimensions[key] < 1
            for key in ("channels", "height", "width", "feature_dimension")
        )
    ):
        raise ValueError(f"Input dimensions for {model_id} are invalid.")
    if (
        input_dimensions["channels"] != 3
        or input_dimensions["height"] != 224
        or input_dimensions["width"] != 224
    ):
        raise ValueError(
            f"{model_id} training input dimensions are incompatible with this loader."
        )
    raw_class_names = metadata.get("class_names")
    if not isinstance(raw_class_names, list):
        raise ValueError(f"Class mapping for {model_id} is missing from training metadata.")
    class_names = _validate_class_names(
        raw_class_names, len(raw_class_names), f"{model_id} training metadata"
    )
    metadata["class_names"] = class_names
    return metadata


def _class_identifier(class_name: str, aliases: dict[str, str]) -> str:
    return aliases.get(class_name, class_name)


def _mapping_id(identifiers: tuple[str, ...]) -> str:
    serialized = "\n".join(sorted(identifiers)).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()[:16]


def _load_predictor(
    model_id: str, config: dict[str, Any], training_metadata: dict[str, Any]
) -> LoadedPredictor:
    if model_id == "dinov2":
        return _load_dinov2(config, training_metadata)
    if model_id == "dinov3":
        return _load_dinov3(config, training_metadata)
    if model_id == "siglipv2":
        return _load_siglipv2(config, training_metadata)
    raise ValueError(f"Unknown model id: {model_id}")


def _validate_class_names(
    value: Any, num_classes: int, model_name: str
) -> tuple[str, ...]:
    try:
        class_names = tuple(value) if not isinstance(value, (str, bytes)) else ()
    except TypeError:
        class_names = ()
    if (
        not class_names
        or len(class_names) != num_classes
        or any(not isinstance(name, str) or not name.strip() for name in class_names)
        or len(set(class_names)) != len(class_names)
    ):
        raise ValueError(
            f"{model_name} class mapping is missing, duplicated, or mismatched "
            "with the classifier output dimension."
        )
    return class_names


def _torch_runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch import nn
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as error:
        raise RuntimeError(
            "Install backend/requirements.txt before loading trained models."
        ) from error
    return torch, (nn, AutoImageProcessor, AutoModel), _device_for(torch)


def _device_for(torch: Any) -> Any:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _safe_torch_load(torch: Any, checkpoint_path: Path) -> Any:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Export the trained checkpoint to {checkpoint_path}.")
    return torch.load(checkpoint_path, map_location="cpu", weights_only=True)


def _model_version(paths: tuple[Path, ...], model_identifier: str) -> str:
    digest = hashlib.sha256(model_identifier.encode("utf-8"))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required model artifact not found: {path}")
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as artifact:
            for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()[:16]


def _load_dinov2(
    config: dict[str, Any], training_metadata: dict[str, Any]
) -> LoadedPredictor:
    torch, modules, device = _torch_runtime()
    nn, _, _ = modules
    checkpoint_path = Path(config["checkpoint_path"])
    checkpoint = _safe_torch_load(torch, checkpoint_path)
    if not isinstance(checkpoint, dict):
        raise ValueError("DINO V2 checkpoint must include state_dict and class_names.")
    state_dict = checkpoint.get("state_dict")
    input_dim = int(checkpoint.get("input_dim", 0))
    num_classes = int(checkpoint.get("num_classes", 0))
    class_names = _validate_class_names(
        checkpoint.get("class_names"), num_classes, "DINO V2"
    )
    if not isinstance(state_dict, dict) or input_dim < 1:
        raise ValueError("DINO V2 checkpoint is missing its classifier state or dimensions.")
    if input_dim != training_metadata["input_dimensions"]["feature_dimension"]:
        raise ValueError("DINO V2 feature dimension differs from training metadata.")

    repo_path = Path(config["backbone_repo_path"])
    backbone_checkpoint = Path(config["backbone_checkpoint_path"])
    if not repo_path.is_dir():
        raise FileNotFoundError(f"Cached DINO V2 torch.hub source not found: {repo_path}")
    if not backbone_checkpoint.is_file():
        raise FileNotFoundError(
            f"Cached DINO V2 pretrained weights not found: {backbone_checkpoint}"
        )
    backbone = torch.hub.load(
        str(repo_path),
        "dinov2_vits14",
        source="local",
        pretrained=True,
        trust_repo=True,
    )
    backbone = backbone.to(device).eval()
    backbone_dim = int(getattr(backbone, "num_features", 0))
    if backbone_dim != input_dim:
        raise ValueError(
            f"DINO V2 backbone emits {backbone_dim} features, "
            f"but the trained head expects {input_dim}."
        )
    classifier = nn.Linear(input_dim, num_classes)
    classifier.load_state_dict(state_dict, strict=True)
    classifier = classifier.to(device).eval()

    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    transform = transforms.Compose(
        [
            transforms.Resize(256, interpolation=InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )

    def predict(image: Image.Image) -> list[float]:
        pixels = transform(image.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            features = backbone(pixels)
            if (
                not isinstance(features, torch.Tensor)
                or features.ndim != 2
                or features.shape[1] != input_dim
            ):
                raise ValueError("DINO V2 backbone returned an invalid feature tensor.")
            probabilities = torch.softmax(classifier(features), dim=1)[0]
        return probabilities.detach().cpu().tolist()

    return LoadedPredictor(
        predict=predict,
        class_names=class_names,
        model_version=_model_version((checkpoint_path,), "dinov2_vits14"),
        preprocessing="Resize(256, bilinear), CenterCrop(224), RGB, ImageNet normalization",
    )


def _load_dinov3(
    config: dict[str, Any], training_metadata: dict[str, Any]
) -> LoadedPredictor:
    torch, modules, device = _torch_runtime()
    nn, AutoImageProcessor, AutoModel = modules
    checkpoint_path = Path(config["checkpoint_path"])
    scaler_path = Path(config["scaler_path"])
    checkpoint = _safe_torch_load(torch, checkpoint_path)
    if not isinstance(checkpoint, dict):
        raise ValueError("DINO V3 checkpoint must include model_state_dict and classes.")
    state_dict = checkpoint.get("model_state_dict")
    input_dim = int(checkpoint.get("input_dim", 0))
    num_classes = int(checkpoint.get("num_classes", 0))
    class_names = _validate_class_names(checkpoint.get("classes"), num_classes, "DINO V3")
    if not isinstance(state_dict, dict) or input_dim != 384:
        raise ValueError("DINO V3 checkpoint dimensions or class order are invalid.")

    model = AutoModel.from_pretrained(config["backbone_id"], local_files_only=True)
    processor = AutoImageProcessor.from_pretrained(
        config["backbone_id"], local_files_only=True
    )
    _verify_image_processor(processor, training_metadata["processor"], "DINO V3")
    backbone_dim = int(getattr(model.config, "hidden_size", 0))
    if (
        backbone_dim != input_dim
        or input_dim != training_metadata["input_dimensions"]["feature_dimension"]
    ):
        raise ValueError(
            f"DINO V3 backbone emits {backbone_dim} features, "
            f"but the trained head expects {input_dim}."
        )

    class DINOv3FeatureHead(nn.Module):
        def __init__(self, feature_dim: int, class_count: int) -> None:
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(feature_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.35),
                nn.Linear(128, class_count),
            )

        def forward(self, features: Any) -> Any:
            return self.network(features)

    head = DINOv3FeatureHead(input_dim, num_classes)
    head.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    head = head.to(device).eval()

    try:
        import joblib
    except ImportError as error:
        raise RuntimeError("Install joblib to load the DINO V3 feature scaler.") from error

    if not scaler_path.is_file():
        raise FileNotFoundError(f"Export the fitted DINO V3 StandardScaler to {scaler_path}.")
    scaler = joblib.load(scaler_path)
    if getattr(scaler, "n_features_in_", None) != input_dim:
        raise ValueError("DINO V3 scaler must be fitted on 384-dimensional features.")

    def predict(image: Image.Image) -> list[float]:
        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            features = outputs.last_hidden_state[:, 0, :]
            if features.ndim != 2 or features.shape[1] != input_dim:
                raise ValueError("DINO V3 backbone returned an invalid feature tensor.")
            scaled = scaler.transform(features.cpu().numpy()).astype("float32")
            logits = head(torch.from_numpy(scaled).to(device))
            probabilities = torch.softmax(logits, dim=1)[0]
        return probabilities.detach().cpu().tolist()

    return LoadedPredictor(
        predict=predict,
        class_names=class_names,
        model_version=_model_version((checkpoint_path, scaler_path), config["backbone_id"]),
        preprocessing="Notebook AutoImageProcessor for facebook/dinov3-vits16-pretrain-lvd1689m",
    )


def _load_siglipv2(
    config: dict[str, Any], training_metadata: dict[str, Any]
) -> LoadedPredictor:
    torch, modules, device = _torch_runtime()
    _, AutoProcessor, AutoModel = modules
    try:
        import joblib
    except ImportError as error:
        raise RuntimeError("Install joblib and scikit-learn for SigLIP V2.") from error

    backbone_path = Path(config["backbone_path"])
    classifier_path = Path(config["classifier_path"])
    scaler_path = Path(config["scaler_path"])
    label_encoder_path = Path(config["label_encoder_path"])
    for artifact in (backbone_path, classifier_path, scaler_path, label_encoder_path):
        if not artifact.exists():
            raise FileNotFoundError(f"Required SigLIP V2 artifact not found: {artifact}")

    processor = AutoProcessor.from_pretrained(backbone_path, local_files_only=True)
    _verify_image_processor(processor, training_metadata["processor"], "SigLIP V2")
    model = AutoModel.from_pretrained(backbone_path, local_files_only=True)
    model = model.to(device).eval()
    classifier = joblib.load(classifier_path)
    scaler = joblib.load(scaler_path)
    label_encoder = joblib.load(label_encoder_path)

    label_classes = getattr(label_encoder, "classes_", None)
    class_names = _validate_class_names(
        label_classes,
        len(label_classes) if label_classes is not None else 0,
        "SigLIP V2",
    )
    classifier_classes = getattr(classifier, "classes_", None)
    if classifier_classes is None or list(classifier_classes) != list(range(len(class_names))):
        raise ValueError("SigLIP classifier output indices do not match its LabelEncoder.")
    feature_dim = int(getattr(model.config.vision_config, "hidden_size", 0))
    scaler_dim = getattr(scaler, "n_features_in_", None)
    classifier_dim = getattr(classifier, "n_features_in_", None)
    if (
        feature_dim < 1
        or scaler_dim != feature_dim
        or classifier_dim != feature_dim
        or feature_dim != training_metadata["input_dimensions"]["feature_dimension"]
    ):
        raise ValueError(
            "SigLIP backbone, scaler, and trained classifier feature dimensions differ."
        )
    if not hasattr(classifier, "predict_proba") or not hasattr(
        label_encoder, "inverse_transform"
    ):
        raise ValueError("SigLIP classifier or LabelEncoder is incompatible.")

    def predict(image: Image.Image) -> list[float]:
        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = model.get_image_features(**inputs)
            features = _feature_tensor(outputs)
            if features.ndim != 2 or features.shape[1] != feature_dim:
                raise ValueError("SigLIP backbone returned an invalid feature tensor.")
            vector = features[0].detach().cpu().numpy().reshape(1, -1)
        probabilities = classifier.predict_proba(scaler.transform(vector))[0]
        return [float(value) for value in probabilities]

    return LoadedPredictor(
        predict=predict,
        class_names=class_names,
        model_version=_model_version(
            (classifier_path, scaler_path, label_encoder_path),
            str(backbone_path.resolve()),
        ),
        preprocessing="Notebook AutoProcessor saved with the local SigLIP 2 backbone",
    )


def _feature_tensor(outputs: Any) -> Any:
    import torch

    if isinstance(outputs, torch.Tensor):
        return outputs
    if getattr(outputs, "pooler_output", None) is not None:
        return outputs.pooler_output
    if getattr(outputs, "last_hidden_state", None) is not None:
        return outputs.last_hidden_state[:, 0, :]
    raise TypeError(f"Unexpected image feature output: {type(outputs).__name__}")


def _verify_image_processor(
    processor: Any, expected: dict[str, Any], model_name: str
) -> None:
    image_processor = getattr(processor, "image_processor", processor)
    size = getattr(image_processor, "size", None)
    expected_size = expected["size"]
    height = getattr(size, "height", None)
    width = getattr(size, "width", None)
    if isinstance(size, dict):
        height = size.get("height")
        width = size.get("width")
    if (
        height != expected_size["height"]
        or width != expected_size["width"]
        or getattr(image_processor, "do_resize", None) is not expected["do_resize"]
    ):
        raise ValueError(f"{model_name} image processor size differs from notebook metadata.")

    for actual_key, expected_key in (
        ("image_mean", "image_mean"),
        ("image_std", "image_std"),
    ):
        actual = getattr(image_processor, actual_key, None)
        target = expected[expected_key]
        if (
            actual is None
            or len(actual) != len(target)
            or any(
                not math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-6)
                for left, right in zip(actual, target)
            )
        ):
            raise ValueError(
                f"{model_name} image processor {actual_key} differs from notebook metadata."
            )

    if int(getattr(image_processor, "resample", -1)) != expected["resample"]:
        raise ValueError(f"{model_name} image interpolation differs from notebook metadata.")
