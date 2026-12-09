"""Run once after a full export: python backend/tests/check_model_export.py."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["INFERENCE_MODE"] = "auto"
os.environ["MODEL_DIR"] = str(ROOT / "artifacts" / "full")
os.environ["MODEL_DEVICE"] = "cuda"
os.environ["DATABASE_PATH"] = str(ROOT / "artifacts" / "model_api_check.sqlite3")

from fastapi.testclient import TestClient  # noqa: E402
from backend.app.main import app  # noqa: E402


def main() -> None:
    split = json.loads((ROOT / "artifacts/full/split_manifest.json").read_text(encoding="utf-8"))
    image = ROOT / split["test"][0]
    with TestClient(app) as client:
        health = client.get("/health").json()
        print("health", health, flush=True)
        assert health["model_ready"]
        metrics = client.get("/metrics").json()
        print("metrics", metrics["available"], metrics["data"]["known_test_count"], flush=True)
        assert metrics["available"] and not metrics["is_mock"]
        with image.open("rb") as file:
            response = client.post("/predict", files={"image": (image.name, file, "image/jpeg")})
        print("prediction", response.status_code, response.json(), flush=True)
        assert response.status_code == 200
        prediction = response.json()
        assert prediction["is_mock"] is False
        assert prediction["crop"] is not None if prediction["accepted"] else prediction["crop"] is None
        assert prediction["condition"] is not None if prediction["accepted"] else prediction["condition"] is None
        rejected = None
        for unfamiliar in sorted((ROOT / "data/cifar10/test").glob("*.png"))[:10]:
            with unfamiliar.open("rb") as file:
                response = client.post("/predict", files={"image": (unfamiliar.name, file, "image/png")})
            assert response.status_code == 200
            if not response.json()["accepted"]:
                rejected = response.json()
                break
        print("withheld", rejected, flush=True)
        assert rejected is not None and rejected["crop"] is None and rejected["condition"] is None
        assert client.get("/history").json()["total"] >= 1


if __name__ == "__main__":
    main()
