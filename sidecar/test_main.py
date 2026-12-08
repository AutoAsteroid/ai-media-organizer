"""Unit tests for the FastAPI sidecar HTTP contract using a lightweight fake backend."""

import json
from typing import Any, Dict, List

from fastapi.testclient import TestClient

from main import ModelBackend, ModelSpec, create_app


class StubBackend(ModelBackend):
    def __init__(self, cached_ids: set[str] | None = None) -> None:
        super().__init__()
        self.device = "cpu"
        self.cached_ids = cached_ids or set()

    def load(self, spec: ModelSpec, allow_download: bool, progress_cb=None) -> Dict[str, Any]:
        if spec.id not in self.cached_ids and not allow_download:
            from fastapi import HTTPException

            raise HTTPException(
                status_code=409,
                detail={"code": "model_not_cached", "model_id": spec.id},
            )
        if progress_cb:
            progress_cb({"phase": "downloading", "model_id": spec.id, "percent": 50.0, "message": "Downloading..."})
            progress_cb({"phase": "ready", "model_id": spec.id, "percent": 100.0, "message": "Ready"})
        self.cached_ids.add(spec.id)
        self.loaded_model_id = spec.id
        self.dim = 4
        return {"model_id": spec.id, "dim": 4, "device": "cpu", "cached": True}

    def embed_images(self, paths: List[str]) -> Dict[str, Any]:
        return {
            "model_id": self.loaded_model_id,
            "dim": 4,
            "vectors": [[1.0, 0.0, 0.0, 0.0] for _ in paths],
            "failed": [],
        }

    def embed_texts(self, texts: List[str]) -> Dict[str, Any]:
        return {
            "model_id": self.loaded_model_id,
            "dim": 4,
            "vectors": [[0.0, 1.0, 0.0, 0.0] for _ in texts],
        }


def test_health_and_consent_gated_download() -> None:
    client = TestClient(create_app(StubBackend()))

    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # Without allow_download, uncached model load must fail with 409 model_not_cached.
    r_deny = client.post("/models/load", json={"model_id": "ViT-B-32", "allow_download": False})
    assert r_deny.status_code == 409
    assert r_deny.json()["detail"]["code"] == "model_not_cached"

    # With user consent (allow_download=True), /models/download streams NDJSON progress events.
    r_dl = client.post("/models/download", json={"model_id": "ViT-B-32", "allow_download": True})
    assert r_dl.status_code == 200
    events = [json.loads(line) for line in r_dl.text.strip().splitlines()]
    assert events[-1]["phase"] == "ready"
    assert events[-1]["percent"] == 100.0

    r_img = client.post("/embed/images", json={"paths": ["a.jpg", "b.jpg"]})
    assert r_img.status_code == 200
    assert len(r_img.json()["vectors"]) == 2

    # Verify non-blocking download status endpoint & health active_download field.
    r_status = client.get("/models/download/status")
    assert r_status.status_code == 200
    assert r_status.json()["phase"] == "ready"
    assert client.get("/health").json()["active_download"]["phase"] == "ready"
