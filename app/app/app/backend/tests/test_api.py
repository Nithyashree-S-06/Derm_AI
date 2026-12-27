import unittest
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from backend import main
from backend.model_loader import ModelRuntime


def fake_runtime(model_id, fail=False):
    def predict(image):
        if fail:
            raise ValueError("simulated test failure")
        return [0.8, 0.2]

    runtime = ModelRuntime(
        model_id=model_id,
        name=model_id,
        notebook_path="training.ipynb",
        artifact_paths=[],
        predictor=predict,
        class_names=("Class A", "Class B"),
        class_identifiers=("Class A", "Class B"),
        class_mapping_id="test-mapping",
        class_mapping_verified=True,
        confidence_threshold=0.5,
        model_version="test-model",
    )
    return runtime


class PredictionApiTests(unittest.TestCase):
    def setUp(self):
        self.models = {
            "dinov2": fake_runtime("dinov2"),
            "dinov3": fake_runtime("dinov3", fail=True),
            "siglipv2": fake_runtime("siglipv2"),
        }
        self.loader_patch = patch.object(main, "load_models", return_value=self.models)
        self.loader_patch.start()
        self.client_context = TestClient(main.app)
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        self.loader_patch.stop()

    def test_one_model_failure_does_not_disable_other_endpoints(self):
        buffer = BytesIO()
        Image.new("RGB", (2, 2), color="white").save(buffer, format="PNG")
        image = buffer.getvalue()
        files = {"image": ("sample.png", image, "image/png")}

        success = self.client.post("/api/predict/dinov2", files=files)
        failure = self.client.post("/api/predict/dinov3", files=files)
        other_success = self.client.post("/api/predict/siglipv2", files=files)

        self.assertEqual(success.status_code, 200)
        self.assertEqual(failure.status_code, 500)
        self.assertEqual(other_success.status_code, 200)
        self.assertEqual(success.json()["status"], "complete")
        self.assertEqual(success.json()["confidence"], 80.0)

    def test_low_confidence_api_response_requests_review_without_disease_label(self):
        self.models["dinov2"].confidence_threshold = 0.9
        buffer = BytesIO()
        Image.new("RGB", (2, 2), color="white").save(buffer, format="PNG")

        response = self.client.post(
            "/api/predict/dinov2",
            files={"image": ("sample.png", buffer.getvalue(), "image/png")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "review_required")
        self.assertIsNone(response.json()["disease"])
        self.assertEqual(response.json()["top_predictions"][0]["disease"], "Class A")

    def test_corrupted_image_is_rejected(self):
        response = self.client.post(
            "/api/predict/dinov2",
            files={"image": ("corrupt.png", b"not an image", "image/png")},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
