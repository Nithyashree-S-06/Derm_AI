import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend import main as api
from backend.config import MODEL_CONFIG
from backend.model_loader import load_models


DATA_DIR = Path(r"C:\Code1\preprocessed data\preprocessed data\preprocessed_data")
DINO3_DIR = Path(r"C:\Code1\preprocessed_data\dinov3_vits16_experiment")
SIGLIP_DIR = DATA_DIR / "siglip2_experiment"


def _first_existing_image(paths):
    for value in paths:
        path = Path(str(value))
        if path.is_file():
            with Image.open(path) as image:
                return image.convert("RGB")
    raise AssertionError("No image from the notebook validation split is available.")


class TrainedModelValidationParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtimes = load_models()
        unavailable = {
            model_id: runtime.error
            for model_id, runtime in cls.runtimes.items()
            if not runtime.loaded
        }
        if unavailable:
            raise AssertionError(f"Trained model startup validation failed: {unavailable}")

    def test_all_three_verified_class_mappings_share_the_same_identifiers(self):
        self.assertEqual(set(self.runtimes), {"dinov2", "dinov3", "siglipv2"})
        self.assertEqual(
            {runtime.class_mapping_id for runtime in self.runtimes.values()},
            {next(iter(self.runtimes.values())).class_mapping_id},
        )
        for runtime in self.runtimes.values():
            self.assertTrue(runtime.class_mapping_verified)
            self.assertEqual(len(runtime.class_names), 12)
            self.assertEqual(len(runtime.class_identifiers), 12)

    def test_all_three_api_routes_process_the_same_validation_image(self):
        validation = np.load(DATA_DIR / "dinov2_12class_features" / "validation_features.npz")
        image = _first_existing_image(validation["paths"])
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        upload = ("validation.png", buffer.getvalue(), "image/png")

        with patch.object(api, "load_models", return_value=dict(self.runtimes)):
            with TestClient(api.app) as client:
                health = client.get("/api/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()["status"], "online")
                for model_id in ("dinov2", "dinov3", "siglipv2"):
                    response = client.post(
                        f"/api/predict/{model_id}",
                        files={"image": upload},
                        headers={"Origin": "http://localhost:5173"},
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(
                        response.headers["access-control-allow-origin"],
                        "http://localhost:5173",
                    )
                    result = response.json()
                    self.assertEqual(result["status"] in {"complete", "review_required"}, True)
                    self.assertTrue(result["class_mapping_verified"])
                    self.assertGreaterEqual(result["latency_ms"], 0)

    def assert_matches_cached_features(self, model_id, image, expected_probabilities, classes):
        result = self.runtimes[model_id].predict(image)
        expected_index = int(np.argmax(expected_probabilities))
        self.assertEqual(result["predicted_class_index"], expected_index)
        self.assertEqual(result["top_predictions"][0]["disease"], classes[expected_index])
        self.assertAlmostEqual(
            result["top_predictions"][0]["confidence"],
            float(expected_probabilities[expected_index] * 100),
            delta=0.11,
        )

    def test_dinov2_matches_notebook_validation_feature_prediction(self):
        checkpoint = torch.load(
            MODEL_CONFIG["dinov2"]["checkpoint_path"],
            map_location="cpu",
            weights_only=True,
        )
        validation = np.load(DATA_DIR / "dinov2_12class_features" / "validation_features.npz")
        classifier = torch.nn.Linear(checkpoint["input_dim"], checkpoint["num_classes"])
        classifier.load_state_dict(checkpoint["state_dict"], strict=True)
        classifier.eval()
        image = _first_existing_image(validation["paths"])
        with torch.inference_mode():
            probabilities = torch.softmax(
                classifier(torch.from_numpy(validation["features"][:1]).float()), dim=1
            )[0].numpy()
        self.assert_matches_cached_features(
            "dinov2", image, probabilities, checkpoint["class_names"]
        )

    def test_dinov3_matches_notebook_validation_feature_prediction(self):
        checkpoint = torch.load(
            MODEL_CONFIG["dinov3"]["checkpoint_path"],
            map_location="cpu",
            weights_only=True,
        )
        features = np.load(DINO3_DIR / "dinov3_features" / "val_features.npy")
        metadata = pd.read_csv(DINO3_DIR / "dinov3_features" / "val_metadata.csv")
        image = _first_existing_image(metadata["image_path"])
        scaler = joblib.load(MODEL_CONFIG["dinov3"]["scaler_path"])
        input_dim = checkpoint["input_dim"]
        class_count = checkpoint["num_classes"]
        class DINOv3FeatureHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.network = torch.nn.Sequential(
                    torch.nn.Linear(input_dim, 128),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.35),
                    torch.nn.Linear(128, class_count),
                )

            def forward(self, features):
                return self.network(features)

        head = DINOv3FeatureHead()
        head.load_state_dict(checkpoint["model_state_dict"], strict=True)
        head.eval()
        with torch.inference_mode():
            scaled = scaler.transform(features[:1]).astype("float32")
            probabilities = torch.softmax(head(torch.from_numpy(scaled)), dim=1)[0].numpy()
        self.assert_matches_cached_features(
            "dinov3", image, probabilities, checkpoint["classes"]
        )

    def test_siglip_matches_notebook_validation_feature_prediction(self):
        classifier = joblib.load(MODEL_CONFIG["siglipv2"]["classifier_path"])
        scaler = joblib.load(MODEL_CONFIG["siglipv2"]["scaler_path"])
        label_encoder = joblib.load(MODEL_CONFIG["siglipv2"]["label_encoder_path"])
        validation = pd.read_csv(SIGLIP_DIR / "siglip2_validation_split.csv")
        features = np.load(SIGLIP_DIR / "features" / "siglip2_features.npy", mmap_mode="r")
        selected_row = None
        image = None
        image_root = DATA_DIR / "processed_images"
        for row in validation.itertuples():
            path = image_root.joinpath(*str(row.image_path).replace("\\", "/").split("/"))
            if path.is_file():
                selected_row = row.feature_row
                image = _first_existing_image([path])
                break
        self.assertIsNotNone(selected_row)
        self.assertIsNotNone(image)
        probabilities = classifier.predict_proba(
            scaler.transform(np.asarray(features[selected_row : selected_row + 1]))
        )[0]
        self.assert_matches_cached_features(
            "siglipv2", image, probabilities, list(label_encoder.classes_)
        )


if __name__ == "__main__":
    unittest.main()
