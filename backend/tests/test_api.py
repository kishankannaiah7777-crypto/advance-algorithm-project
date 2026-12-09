import io
import os
import tempfile
import unittest

from fastapi.testclient import TestClient
from PIL import Image


def jpeg():
    image = Image.new("RGB", (32, 32), "green")
    output = io.BytesIO()
    image.save(output, format="JPEG")
    return output.getvalue()


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        os.environ["DATABASE_PATH"] = os.path.join(self.directory.name, "history.sqlite3")
        os.environ["INFERENCE_MODE"] = "mock"
        from backend.app.main import app
        self.client_context = TestClient(app)
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        self.directory.cleanup()

    def predict(self, scenario):
        return self.client.post("/predict", files={"image": ("crop.jpg", jpeg(), "image/jpeg")}, data={"mock_scenario": scenario})

    def test_all_mock_outcomes_and_history(self):
        for scenario in ("healthy", "diseased"):
            response = self.predict(scenario)
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["accepted"])
            self.assertTrue(response.json()["is_mock"])
        for scenario in ("unfamiliar_crop", "unfamiliar_disease", "non_agricultural", "low_confidence"):
            response = self.predict(scenario)
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertFalse(result["accepted"])
            self.assertEqual(result["rejection_kind"], "irrelevant" if scenario == "non_agricultural" else "withheld")
            self.assertIsNone(result["crop"])
            self.assertIsNone(result["condition"])
            self.assertIsNotNone(result["rejection_reason"])
        self.assertEqual(self.client.get("/history?status=irrelevant").json()["total"], 1)
        self.assertEqual(self.client.get("/history?status=withheld").json()["total"], 3)
        self.assertEqual(self.client.get("/history/stats").json(), {"total": 6, "accepted": 2, "rejected": 4, "mock": 6})
        self.assertEqual(self.client.get("/history?status=rejected").json()["total"], 4)

    def test_upload_validation_and_demo_errors_do_not_enter_history(self):
        response = self.client.post("/predict", files={"image": ("bad.jpg", b"not an image", "image/jpeg")})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.predict("invalid_upload").status_code, 422)
        self.assertEqual(self.predict("backend_failure").status_code, 503)
        self.assertEqual(self.client.get("/history/stats").json()["total"], 0)

    def test_metrics_are_unavailable_in_mock_mode(self):
        self.assertEqual(self.client.get("/metrics").json(), {"available": False, "is_mock": True, "data": None})


if __name__ == "__main__":
    unittest.main()
