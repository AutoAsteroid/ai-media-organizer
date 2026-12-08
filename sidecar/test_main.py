"""Unit tests for the FastAPI sidecar contract without binding OS sockets."""

import time
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List
from unittest.mock import patch

from fastapi import HTTPException

from main import (
    ClusterRequest,
    EmbedImagesRequest,
    LabelRequest,
    LoadModelRequest,
    ModelBackend,
    ModelSpec,
    _clean_vlm_label,
    create_app,
)


class StubBackend(ModelBackend):
    def __init__(self, cached_ids: set[str] | None = None) -> None:
        super().__init__()
        self.device = "cpu"
        self.cached_ids = cached_ids or set()

    def load(self, spec: ModelSpec, allow_download: bool, progress_cb=None) -> Dict[str, Any]:
        if spec.id not in self.cached_ids and not allow_download:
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


def _route_map(backend_instance: ModelBackend) -> Dict[str, Callable[..., Any]]:
    fastapi_app = create_app(backend_instance)
    return {r.path: r.endpoint for r in fastapi_app.routes if hasattr(r, "endpoint")}


def test_health_and_consent_gated_download() -> None:
    routes = _route_map(StubBackend())

    assert routes["/health"]()["status"] == "ok"

    # Without allow_download, uncached model load must fail with 409 model_not_cached.
    try:
        routes["/models/load"](LoadModelRequest(model_id="ViT-B-32", allow_download=False))
        raise AssertionError("expected 409 HTTPException for uncached model without consent")
    except HTTPException as exc:
        assert exc.status_code == 409
        assert exc.detail["code"] == "model_not_cached"

    # With user consent (allow_download=True), /models/download returns a StreamingResponse
    # and /models/download/start drives background progress to ready.
    stream_resp = routes["/models/download"](LoadModelRequest(model_id="ViT-B-32", allow_download=True))
    assert stream_resp.media_type == "application/x-ndjson"

    start_res = routes["/models/download/start"](LoadModelRequest(model_id="ViT-B-32", allow_download=True))
    assert start_res["started"] is True
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if routes["/models/download/status"]()["phase"] == "ready":
            break
        time.sleep(0.02)

    img_res = routes["/embed/images"](EmbedImagesRequest(paths=["a.jpg", "b.jpg"]))
    assert len(img_res["vectors"]) == 2

    # Verify non-blocking download status endpoint & health active_download field.
    assert routes["/models/download/status"]()["phase"] == "ready"
    assert routes["/health"]()["active_download"]["phase"] == "ready"


def test_hdbscan_uses_min_cluster_size_not_kmeans_n_clusters() -> None:
    routes = _route_map(StubBackend())
    # Three clearly separated dense groups of size 3 plus 1 outlier, while decoy n_clusters=2.
    vectors = [
        [1.0, 0.0, 0.0],
        [0.99, 0.1, 0.0],
        [0.98, 0.12, 0.0],
        [0.0, 1.0, 0.0],
        [0.1, 0.99, 0.0],
        [0.12, 0.98, 0.0],
        [0.0, 0.0, 1.0],
        [0.05, 0.0, 0.99],
        [0.0, 0.05, 0.99],
        [0.58, 0.58, 0.58],
    ]
    res = routes["/cluster"](
        ClusterRequest(vectors=vectors, method="hdbscan", n_clusters=2, min_cluster_size=3),
    )
    non_noise = {lbl for lbl in res["labels"] if lbl >= 0}
    assert len(non_noise) == 3, f"expected 3 HDBSCAN clusters instead of decoy kmeans n_clusters=2, got {res['labels']}"


def test_hdbscan_high_dim_respects_min_cluster_size() -> None:
    import numpy as np

    routes = _route_map(StubBackend())
    rng = np.random.default_rng(11)
    centers = rng.normal(size=(5, 512))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    xs = np.vstack([c + 0.14 * rng.normal(size=(sz, 512)) for c, sz in zip(centers, [40, 30, 20, 15, 6])])
    xs /= np.linalg.norm(xs, axis=1, keepdims=True)

    res = routes["/cluster"](
        ClusterRequest(vectors=xs.tolist(), method="hdbscan", n_clusters=2, min_cluster_size=12),
    )
    non_noise = {lbl for lbl in res["labels"] if lbl >= 0}
    assert len(non_noise) >= 4, f"expected >=4 clusters on 512d CLIP-like vectors with min_cluster_size=12, got {res['labels']}"
    for cid in non_noise:
        assert len(res["centroids"][str(cid)]) == 512


def test_vlm_label_cleaning_and_multimodal_images(tmp_path: Path | None = None) -> None:
    assert _clean_vlm_label("<think>reasoning</think>\nFolder Name: **Japan Cherry Blossoms**") == "Japan Cherry Blossoms"
    assert _clean_vlm_label("Photos") == ""

    from PIL import Image

    temp_ctx = None
    if tmp_path is None:
        temp_ctx = tempfile.TemporaryDirectory()
        tmp_path = Path(temp_ctx.name)

    try:
        img_path = tmp_path / "sample.png"
        Image.new("RGB", (64, 64), color=(20, 140, 220)).save(img_path)

        routes = _route_map(StubBackend())

        class FakeResp:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> Dict[str, Any]:
                return {"message": {"content": '<think>checking</think>\nCategory: "Coastal Sunsets"'}}

        with patch("httpx.post", return_value=FakeResp()) as mock_post:
            res = routes["/label"](
                LabelRequest(
                    centroid=[1.0, 0.0, 0.0, 0.0],
                    vocabulary=["Travel"],
                    sample_image_paths=[str(tmp_path / "missing.mp4"), str(img_path)],
                    vlm_enabled=True,
                    vlm_endpoint="http://127.0.0.1:11434",
                    vlm_model="qwen3-vl:8b",
                ),
            )
        assert mock_post.called
        assert len(mock_post.call_args.kwargs["json"]["messages"][0]["images"]) == 1
        assert res["suggestions"][0] == {"label": "Coastal Sunsets", "score": 1.0, "source": "vlm"}
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    test_health_and_consent_gated_download()
    test_hdbscan_uses_min_cluster_size_not_kmeans_n_clusters()
    test_hdbscan_high_dim_respects_min_cluster_size()
    test_vlm_label_cleaning_and_multimodal_images()
    print("ALL 4 SIDECAR TESTS PASSED")
