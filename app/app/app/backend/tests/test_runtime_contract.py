import unittest

from PIL import Image

from backend.model_loader import ModelRuntime


class ModelRuntimeContractTests(unittest.TestCase):
    def make_runtime(self, probabilities, threshold=0.7):
        return ModelRuntime(
            model_id="siglipv2",
            name="SigLIP V2",
            notebook_path="training.ipynb",
            artifact_paths=[],
            predictor=lambda image: probabilities,
            class_names=("BKL", "Nevus"),
            class_identifiers=(
                "Benign Keratosis-like Lesions (BKL)",
                "Nevus",
            ),
            class_mapping_id="verified-map",
            class_mapping_verified=True,
            confidence_threshold=threshold,
            model_version="test-model",
        )

    def test_low_confidence_withholds_disease_label(self):
        result = self.make_runtime([0.62, 0.38]).predict(Image.new("RGB", (2, 2)))

        self.assertEqual(result["status"], "review_required")
        self.assertIsNone(result["disease"])
        self.assertIsNone(result["disease_id"])
        self.assertEqual(result["top_predictions"][0]["disease"], "BKL")
        self.assertEqual(result["top_predictions"][0]["disease_id"], "Benign Keratosis-like Lesions (BKL)")

    def test_accepted_prediction_preserves_original_class_name_and_index(self):
        result = self.make_runtime([0.78, 0.22], threshold=0.7).predict(
            Image.new("RGB", (2, 2))
        )

        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["disease"], "BKL")
        self.assertEqual(result["disease_id"], "Benign Keratosis-like Lesions (BKL)")
        self.assertEqual(result["predicted_class_index"], 0)
        self.assertEqual(result["confidence"], 78.0)

    def test_invalid_output_dimension_or_probability_distribution_fails(self):
        with self.assertRaisesRegex(ValueError, "scores"):
            self.make_runtime([1.0]).predict(Image.new("RGB", (2, 2)))
        with self.assertRaisesRegex(ValueError, "sum to one"):
            self.make_runtime([0.7, 0.4]).predict(Image.new("RGB", (2, 2)))


if __name__ == "__main__":
    unittest.main()
