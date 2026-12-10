"""Local AI Media Organizer FastAPI Sidecar.

Provides joint image/text embeddings (OpenCLIP / SigLIP), consent-gated model
downloads with streaming progress, Mode C clustering, and optional Ollama VLM
cluster labeling. Auto-selects CUDA -> MPS -> CPU compute devices.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    arch: str
    pretrained: str
    approx_size_mb: int
    description: str
    recommended: bool = False


# Curated public multimodal models (all share an image+text cosine space).
# Weights are NEVER bundled; they are fetched only when allow_download=True.
CATALOG_MODELS: List[ModelSpec] = [
    ModelSpec(
        id="ViT-B-32",
        display_name="CLIP ViT-B/32 (Fast & Light)",
        arch="ViT-B-32",
        pretrained="laion2b_s34b_b79k",
        approx_size_mb=350,
        description="Fastest startup and low memory usage; great default for 10k-50k libraries.",
        recommended=True,
    ),
    ModelSpec(
        id="ViT-B-16",
        display_name="CLIP ViT-B/16 (Balanced)",
        arch="ViT-B-16",
        pretrained="laion2b_s34b_b88k",
        approx_size_mb=590,
        description="Higher spatial detail than ViT-B/32 at moderate compute cost.",
    ),
    ModelSpec(
        id="ViT-B-16-SigLIP",
        display_name="SigLIP ViT-B/16 (High Zero-Shot Accuracy)",
        arch="ViT-B-16-SigLIP",
        pretrained="webli",
        approx_size_mb=820,
        description="Strong zero-shot text-to-image category matching for Mode A.",
    ),
    ModelSpec(
        id="ViT-L-14",
        display_name="CLIP ViT-L/14 (Best Quality, Heavy)",
        arch="ViT-L-14",
        pretrained="laion2b_s32b_b82k",
        approx_size_mb=1710,
        description="Highest semantic precision; recommended with CUDA or Apple Silicon GPU.",
    ),
]

CATALOG_BY_ID: Dict[str, ModelSpec] = {m.id: m for m in CATALOG_MODELS}


def resolve_model_spec(model_id: str, arch: Optional[str] = None, pretrained: Optional[str] = None) -> ModelSpec:
    if model_id in CATALOG_BY_ID:
        return CATALOG_BY_ID[model_id]
    if arch and pretrained:
        return ModelSpec(
            id=model_id,
            display_name=model_id,
            arch=arch,
            pretrained=pretrained,
            approx_size_mb=0,
            description="Custom OpenCLIP model",
        )
    raise HTTPException(status_code=400, detail=f"Unknown model_id '{model_id}' and no arch/pretrained provided.")


def get_cache_dir() -> str:
    return os.environ.get("HF_HOME") or os.environ.get("TORCH_HOME") or str(Path.home() / ".cache" / "huggingface")


def _get_watch_dirs() -> List[Path]:
    """Returns deduplicated non-overlapping cache roots where OpenCLIP/HuggingFace/PyTorch store downloads."""
    raw: List[str] = []
    for env_key in ("HF_HOME", "HF_HUB_CACHE", "TORCH_HOME"):
        v = os.environ.get(env_key)
        if v:
            raw.append(v)
    try:
        from huggingface_hub import constants as hf_const  # type: ignore

        if getattr(hf_const, "HF_HUB_CACHE", None):
            raw.append(str(hf_const.HF_HUB_CACHE))
        if getattr(hf_const, "HF_HOME", None):
            raw.append(str(hf_const.HF_HOME))
    except Exception:
        pass
    try:
        import torch  # type: ignore

        raw.append(str(torch.hub.get_dir()))
    except Exception:
        pass
    raw.append(str(Path.home() / ".cache" / "huggingface"))
    raw.append(str(Path.home() / ".cache" / "clip"))

    resolved: List[Path] = []
    for item in raw:
        try:
            p = Path(item).expanduser().resolve()
        except Exception:
            p = Path(item).expanduser()
        if p not in resolved:
            resolved.append(p)

    # Drop subdirectories already covered by a parent watch root so bytes are never double-counted.
    top_roots: List[Path] = []
    for p in resolved:
        if any(p != other and other in p.parents for other in resolved):
            continue
        top_roots.append(p)
    return top_roots


def detect_device() -> Tuple[str, str]:
    """Selects cuda -> mps -> cpu, running a CUDA kernel check so unsupported
    GPU architectures (e.g. Blackwell sm_120 on older CUDA wheels) fall back cleanly."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            try:
                _ = (torch.zeros(4, device="cuda") + 1).sum().item()
                return "cuda", ""
            except RuntimeError as exc:
                msg = f"CUDA kernel test failed ({exc}); falling back to CPU."
                print(f"[sidecar] WARNING: {msg}", flush=True)
                return "cpu", msg
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", ""
    except Exception:
        pass
    return "cpu", ""


def _check_model_deps(spec: ModelSpec) -> None:
    if "siglip" not in spec.arch.lower():
        return
    missing_pkgs: List[str] = []
    for mod_name, pkg_name in (
        ("transformers", "transformers"),
        ("sentencepiece", "sentencepiece"),
        ("google.protobuf", "protobuf"),
    ):
        try:
            __import__(mod_name)
        except ImportError:
            missing_pkgs.append(pkg_name)
    if missing_pkgs:
        raise HTTPException(
            status_code=424,
            detail={
                "code": "missing_model_deps",
                "model_id": spec.id,
                "missing": missing_pkgs,
                "message": f"{spec.display_name} requires Python packages ({', '.join(missing_pkgs)}).",
            },
        )


def is_model_cached(spec: ModelSpec) -> bool:
    """Checks whether model weights exist locally without initiating any download."""
    try:
        import open_clip  # type: ignore

        cfg = open_clip.get_pretrained_cfg(spec.arch, spec.pretrained)
        if not cfg:
            return False
        hf_hub = cfg.get("hf_hub")
        if hf_hub:
            from huggingface_hub import try_to_load_from_cache  # type: ignore

            repo_id = hf_hub.rstrip("/")
            hub_cache = os.environ.get("HF_HUB_CACHE") or None
            for fname in (
                "open_clip_pytorch_model.bin",
                "open_clip_model.safetensors",
                "pytorch_model.bin",
                "model.safetensors",
            ):
                hit = try_to_load_from_cache(repo_id=repo_id, filename=fname, cache_dir=hub_cache)
                if isinstance(hit, str) and Path(hit).exists():
                    return True
            return False

        # Fallback for direct URL checkpoints cached in TORCH_HOME / open_clip cache.
        url = cfg.get("url", "")
        if url:
            filename = Path(url.split("?")[0]).name
            cache_root = Path(os.environ.get("TORCH_HOME") or (Path.home() / ".cache" / "clip"))
            for p in cache_root.rglob(filename):
                if p.is_file() and p.stat().st_size > 0:
                    return True
    except Exception:
        return False
    return False


class ModelBackend:
    """Manages loaded OpenCLIP model state and inference on the detected device."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.progress_lock = threading.Lock()
        self.device, self.cuda_warning = detect_device()
        self.loaded_model_id: Optional[str] = None
        self.model: Any = None
        self.preprocess: Any = None
        self.tokenizer: Any = None
        self.dim: int = 0
        self.active_download: Optional[Dict[str, Any]] = None

    def set_download_progress(self, ev: Dict[str, Any]) -> None:
        with self.progress_lock:
            self.active_download = dict(ev)

    def get_download_status(self) -> Dict[str, Any]:
        with self.progress_lock:
            if self.active_download is None:
                return {"phase": "idle", "model_id": self.loaded_model_id or "", "percent": 0.0, "message": ""}
            return dict(self.active_download)

    def load(
        self,
        spec: ModelSpec,
        allow_download: bool,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            expected_bytes = max(spec.approx_size_mb * 1024 * 1024, 1)
            if self.loaded_model_id == spec.id and self.model is not None:
                if progress_cb:
                    progress_cb({
                        "phase": "ready",
                        "model_id": spec.id,
                        "downloaded_bytes": expected_bytes,
                        "total_bytes": expected_bytes,
                        "percent": 100.0,
                        "message": f"{spec.display_name} ready on {self.device.upper()}",
                    })
                return {"model_id": spec.id, "dim": self.dim, "device": self.device, "cached": True}

            cached = is_model_cached(spec)
            if not cached and not allow_download:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "model_not_cached",
                        "model_id": spec.id,
                        "approx_size_mb": spec.approx_size_mb,
                        "message": f"Model '{spec.id}' is not cached locally and allow_download is false.",
                    },
                )

            if progress_cb:
                phase = "loading" if cached else "downloading"
                msg = f"Loading {spec.display_name} from local cache..." if cached else f"Downloading {spec.display_name} (~{spec.approx_size_mb} MB)..."
                progress_cb({
                    "phase": phase,
                    "model_id": spec.id,
                    "downloaded_bytes": 0,
                    "total_bytes": expected_bytes,
                    "percent": 10.0 if cached else 2.0,
                    "speed_mbps": 0.0,
                    "message": msg,
                })

            import open_clip  # type: ignore
            import torch  # type: ignore

            _check_model_deps(spec)

            # Monitor cache directories growth in background while downloading weights
            # so the UI progress bar advances smoothly with live MB/s during fetches.
            stop_monitor = threading.Event()
            watch_dirs = _get_watch_dirs()
            start_bytes = _dirs_size_bytes(watch_dirs)
            last_bytes = 0
            last_time = time.monotonic()

            def _monitor() -> None:
                nonlocal last_bytes, last_time
                smooth_speed = 0.0
                while not stop_monitor.is_set() and not cached:
                    now = time.monotonic()
                    current_bytes = max(0, _dirs_size_bytes(watch_dirs) - start_bytes)
                    dt = now - last_time
                    if dt >= 0.2:
                        inst_mbps = max(0.0, (current_bytes - last_bytes) / (1024.0 * 1024.0) / dt)
                        smooth_speed = inst_mbps if smooth_speed <= 0.0 else (0.5 * inst_mbps + 0.5 * smooth_speed)
                        last_bytes = current_bytes
                        last_time = now
                    pct = min(94.0, max(2.0, (current_bytes / expected_bytes) * 100.0))
                    dl_mb = current_bytes / (1024.0 * 1024.0)
                    tot_mb = expected_bytes / (1024.0 * 1024.0)
                    if progress_cb:
                        progress_cb({
                            "phase": "downloading",
                            "model_id": spec.id,
                            "downloaded_bytes": current_bytes,
                            "total_bytes": expected_bytes,
                            "percent": round(pct, 1),
                            "speed_mbps": round(smooth_speed, 2),
                            "message": f"Downloading {spec.display_name} ({dl_mb:.1f} / {tot_mb:.0f} MB)...",
                        })
                    stop_monitor.wait(0.25)

            mon_thread = threading.Thread(target=_monitor, daemon=True)
            if progress_cb and not cached:
                mon_thread.start()

            try:
                try:
                    model, _, preprocess = open_clip.create_model_and_transforms(
                        spec.arch, pretrained=spec.pretrained, device=self.device
                    )
                    model.eval()
                    tokenizer = open_clip.get_tokenizer(spec.arch)

                    # Probe embedding dimension and verify an actual forward pass on device.
                    with torch.no_grad():
                        tokens = tokenizer(["probe"]).to(self.device)
                        feat = model.encode_text(tokens)
                        dim = int(feat.shape[-1])
                except RuntimeError as exc:
                    if self.device != "cuda":
                        raise
                    self.cuda_warning = f"CUDA model execution failed ({exc}); fell back to CPU."
                    print(f"[sidecar] WARNING: {self.cuda_warning}", flush=True)
                    self.device = "cpu"
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    model, _, preprocess = open_clip.create_model_and_transforms(
                        spec.arch, pretrained=spec.pretrained, device="cpu"
                    )
                    model.eval()
                    tokenizer = open_clip.get_tokenizer(spec.arch)
                    with torch.no_grad():
                        tokens = tokenizer(["probe"]).to("cpu")
                        feat = model.encode_text(tokens)
                        dim = int(feat.shape[-1])
            finally:
                stop_monitor.set()
                if mon_thread.is_alive():
                    mon_thread.join(timeout=1.0)

            self.model = model
            self.preprocess = preprocess
            self.tokenizer = tokenizer
            self.loaded_model_id = spec.id
            self.dim = dim

            if progress_cb:
                progress_cb({
                    "phase": "ready",
                    "model_id": spec.id,
                    "downloaded_bytes": expected_bytes,
                    "total_bytes": expected_bytes,
                    "percent": 100.0,
                    "message": f"{spec.display_name} ready on {self.device.upper()}",
                })

            return {"model_id": spec.id, "dim": self.dim, "device": self.device, "cached": True}

    def embed_images(self, paths: List[str]) -> Dict[str, Any]:
        if self.model is None:
            raise HTTPException(status_code=409, detail={"code": "model_not_loaded", "message": "No model loaded."})

        import torch  # type: ignore
        from PIL import Image  # type: ignore

        failed = []
        vectors: List[Optional[List[float]]] = [None] * len(paths)
        microbatch_size = 32
        for start in range(0, len(paths), microbatch_size):
            tensors = []
            valid_indices = []
            end = min(start + microbatch_size, len(paths))
            for idx in range(start, end):
                p = paths[idx]
                try:
                    with Image.open(p) as im:
                        rgb = im.convert("RGB")
                        tensors.append(self.preprocess(rgb))
                        valid_indices.append(idx)
                except Exception as exc:
                    failed.append({"path": p, "error": str(exc)})

            if tensors:
                batch = torch.stack(tensors).to(self.device)
                with torch.no_grad():
                    feats = self.model.encode_image(batch)
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    arr = feats.cpu().numpy().astype("float32")
                for pos, orig_idx in enumerate(valid_indices):
                    vectors[orig_idx] = arr[pos].tolist()

        return {
            "model_id": self.loaded_model_id,
            "dim": self.dim,
            "vectors": vectors,
            "failed": failed,
        }

    def embed_texts(self, texts: List[str]) -> Dict[str, Any]:
        if self.model is None:
            raise HTTPException(status_code=409, detail={"code": "model_not_loaded", "message": "No model loaded."})

        import torch  # type: ignore

        if not texts:
            return {"model_id": self.loaded_model_id, "dim": self.dim, "vectors": []}

        tokens = self.tokenizer(texts).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            arr = feats.cpu().numpy().astype("float32")
        return {
            "model_id": self.loaded_model_id,
            "dim": self.dim,
            "vectors": [row.tolist() for row in arr],
        }


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _dirs_size_bytes(paths: List[Path]) -> int:
    return sum(_dir_size_bytes(p) for p in paths)


# --- Request/Response Pydantic Schemas ---


class LoadModelRequest(BaseModel):
    model_id: str = "ViT-B-32"
    arch: Optional[str] = None
    pretrained: Optional[str] = None
    allow_download: bool = False


class EmbedImagesRequest(BaseModel):
    paths: List[str] = Field(default_factory=list)


class EmbedTextsRequest(BaseModel):
    texts: List[str] = Field(default_factory=list)


class ClusterRequest(BaseModel):
    vectors: List[List[float]]
    method: str = "kmeans"  # "kmeans" or "hdbscan"
    n_clusters: int = 8
    min_cluster_size: int = 5


class LabelRequest(BaseModel):
    centroid: List[float]
    vocabulary: List[str] = Field(default_factory=list)
    sample_image_paths: List[str] = Field(default_factory=list)
    vlm_enabled: bool = False
    vlm_endpoint: str = "http://127.0.0.1:11434"
    vlm_model: str = ""


def create_app(backend_instance: Optional[ModelBackend] = None) -> FastAPI:
    app = FastAPI(title="Local AI Media Organizer Sidecar", version="0.1.0")
    be = backend_instance or ModelBackend()

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "device": be.device,
            "loaded_model": be.loaded_model_id or "",
            "dim": be.dim,
            "cache_dir": get_cache_dir(),
            "cuda_warning": be.cuda_warning,
            "active_download": be.get_download_status(),
        }

    @app.get("/models/download/status")
    def download_status() -> Dict[str, Any]:
        return be.get_download_status()

    @app.post("/models/download/start", status_code=202)
    def start_download(req: LoadModelRequest) -> Dict[str, Any]:
        spec = resolve_model_spec(req.model_id, req.arch, req.pretrained)
        if not req.allow_download and not is_model_cached(spec):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "model_not_cached",
                    "model_id": spec.id,
                    "approx_size_mb": spec.approx_size_mb,
                    "message": "Explicit user consent (allow_download=true) is required to download model weights.",
                },
            )
        be.set_download_progress({
            "phase": "checking",
            "model_id": spec.id,
            "downloaded_bytes": 0,
            "total_bytes": spec.approx_size_mb * 1024 * 1024,
            "percent": 0.0,
            "message": f"Starting {spec.display_name}...",
        })

        def bg_worker() -> None:
            try:
                be.load(spec, allow_download=req.allow_download, progress_cb=be.set_download_progress)
            except HTTPException as exc:
                be.set_download_progress({"phase": "error", "model_id": spec.id, "percent": 0.0, "message": str(exc.detail)})
            except Exception as exc:
                be.set_download_progress({"phase": "error", "model_id": spec.id, "percent": 0.0, "message": str(exc)})

        threading.Thread(target=bg_worker, daemon=True).start()
        return {"started": True, "model_id": spec.id}

    @app.get("/models")
    def list_models() -> Dict[str, Any]:
        models = []
        for spec in CATALOG_MODELS:
            entry = asdict(spec)
            entry["cached"] = is_model_cached(spec)
            entry["loaded"] = be.loaded_model_id == spec.id
            models.append(entry)
        return {"models": models, "device": be.device, "cache_dir": get_cache_dir()}

    @app.post("/models/load")
    def load_model(req: LoadModelRequest) -> Dict[str, Any]:
        spec = resolve_model_spec(req.model_id, req.arch, req.pretrained)
        try:
            return be.load(spec, allow_download=req.allow_download)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"code": "model_load_failed", "model_id": spec.id, "message": str(exc)},
            ) from exc

    @app.post("/models/download")
    def download_model(req: LoadModelRequest) -> StreamingResponse:
        spec = resolve_model_spec(req.model_id, req.arch, req.pretrained)
        _check_model_deps(spec)
        if not req.allow_download and not is_model_cached(spec):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "model_not_cached",
                    "model_id": spec.id,
                    "approx_size_mb": spec.approx_size_mb,
                    "message": "Explicit user consent (allow_download=true) is required to download model weights.",
                },
            )

        def event_stream():
            events: List[Dict[str, Any]] = []
            cond = threading.Condition()
            done = {"flag": False, "error": None}

            def push(ev: Dict[str, Any]) -> None:
                be.set_download_progress(ev)
                with cond:
                    events.append(ev)
                    cond.notify_all()

            def worker() -> None:
                try:
                    be.load(spec, allow_download=req.allow_download, progress_cb=push)
                except HTTPException as exc:
                    be.set_download_progress({"phase": "error", "model_id": spec.id, "percent": 0.0, "message": str(exc.detail)})
                    with cond:
                        done["error"] = exc.detail
                except Exception as exc:
                    be.set_download_progress({"phase": "error", "model_id": spec.id, "percent": 0.0, "message": str(exc)})
                    with cond:
                        done["error"] = str(exc)
                finally:
                    with cond:
                        done["flag"] = True
                        cond.notify_all()

            t = threading.Thread(target=worker, daemon=True)
            t.start()

            idx = 0
            while True:
                with cond:
                    while idx >= len(events) and not done["flag"]:
                        cond.wait(timeout=0.5)
                    batch = events[idx:]
                    idx = len(events)
                    is_done = bool(done["flag"])
                    err_val = done["error"]
                for ev in batch:
                    yield json.dumps(ev) + "\n"
                if is_done:
                    if err_val is not None:
                        yield json.dumps({"phase": "error", "model_id": spec.id, "message": str(err_val)}) + "\n"
                    break

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    @app.post("/embed/images")
    def embed_images(req: EmbedImagesRequest) -> Dict[str, Any]:
        return be.embed_images(req.paths)

    @app.post("/embed/texts")
    def embed_texts(req: EmbedTextsRequest) -> Dict[str, Any]:
        return be.embed_texts(req.texts)

    @app.post("/cluster")
    def cluster_vectors(req: ClusterRequest) -> Dict[str, Any]:
        import numpy as np  # type: ignore
        from sklearn.cluster import KMeans  # type: ignore

        if not req.vectors:
            return {"labels": [], "centroids": [], "representative_indices": {}}

        x = np.asarray(req.vectors, dtype="float32")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.clip(norms, 1e-12, None)

        labels: np.ndarray
        if req.method == "hdbscan":
            if len(x) < 2:
                labels = np.zeros(len(x), dtype=int)
            else:
                min_size = min(len(x), max(2, req.min_cluster_size))
                # High-dimensional CLIP/SigLIP vectors (512-768d) suffer from distance
                # concentration under Euclidean HDBSCAN, collapsing into 1-2 giant clusters.
                x_cluster = x
                if x.shape[1] > 24 and len(x) > 10:
                    from sklearn.decomposition import PCA  # type: ignore

                    n_comp = min(24, len(x) - 1, x.shape[1])
                    if n_comp >= 2:
                        x_proj = PCA(n_components=n_comp, random_state=42).fit_transform(x)
                        proj_norms = np.linalg.norm(x_proj, axis=1, keepdims=True)
                        x_cluster = x_proj / np.clip(proj_norms, 1e-12, None)

                min_samples = min(min_size, max(2, min(3, min_size // 3)))
                try:
                    from sklearn.cluster import HDBSCAN  # type: ignore

                    kwargs: Dict[str, Any] = {
                        "min_cluster_size": min_size,
                        "min_samples": min_samples,
                        "cluster_selection_method": "leaf",
                        "metric": "euclidean",
                    }
                    if "copy" in inspect.signature(HDBSCAN.__init__).parameters:
                        kwargs["copy"] = True
                    labels = HDBSCAN(**kwargs).fit_predict(x_cluster)
                except ImportError:
                    try:
                        import hdbscan  # type: ignore

                        labels = hdbscan.HDBSCAN(
                            min_cluster_size=min_size,
                            min_samples=min_samples,
                            cluster_selection_method="leaf",
                            metric="euclidean",
                        ).fit_predict(x_cluster)
                    except ImportError:
                        k = max(1, min(req.n_clusters, len(x)))
                        labels = KMeans(n_clusters=k, n_init="auto", random_state=42).fit_predict(x)
        else:
            k = max(1, min(req.n_clusters, len(x)))
            labels = KMeans(n_clusters=k, n_init="auto", random_state=42).fit_predict(x)

        centroids: Dict[str, List[float]] = {}
        reps: Dict[str, List[int]] = {}
        for cid in sorted(set(int(v) for v in labels if v >= 0)):
            idxs = np.where(labels == cid)[0]
            mean_vec = x[idxs].mean(axis=0)
            mean_vec = mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-12)
            centroids[str(cid)] = mean_vec.tolist()
            sims = x[idxs] @ mean_vec
            top_order = idxs[np.argsort(-sims)[:3]]
            reps[str(cid)] = [int(i) for i in top_order]

        return {
            "labels": [int(v) for v in labels],
            "centroids": centroids,
            "representative_indices": reps,
        }

    @app.post("/label")
    def suggest_label(req: LabelRequest) -> Dict[str, Any]:
        import numpy as np  # type: ignore

        suggestions: List[Dict[str, Any]] = []
        if req.vlm_enabled and req.vlm_model and req.sample_image_paths:
            vlm_name = _query_ollama_vlm(req.vlm_endpoint, req.vlm_model, req.sample_image_paths[:3])
            if vlm_name:
                suggestions.append({"label": vlm_name, "score": 1.0, "source": "vlm"})

        vocab = req.vocabulary or [
            "Travel", "Family", "Nature", "Food", "Pets", "Screenshots",
            "Receipts", "Architecture", "Portraits", "Sports", "Events", "Art",
        ]
        if vocab and be.model is not None:
            txt_res = be.embed_texts(vocab)
            c = np.asarray(req.centroid, dtype="float32")
            c = c / max(float(np.linalg.norm(c)), 1e-12)
            mat = np.asarray(txt_res["vectors"], dtype="float32")
            scores = mat @ c
            order = np.argsort(-scores)[:5]
            for idx in order:
                suggestions.append({"label": vocab[int(idx)], "score": float(scores[int(idx)]), "source": "clip_vocab"})

        return {"suggestions": suggestions}

    return app


def _encode_vlm_image(path: str) -> Optional[str]:
    try:
        from PIL import Image, ImageOps  # type: ignore

        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((512, 512))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def _clean_vlm_label(raw: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", str(raw), flags=re.DOTALL | re.IGNORECASE)
    generic = {"photos", "images", "pictures", "folder", "category", "misc", "miscellaneous", "other", "unknown", "untitled"}
    for line in text.splitlines():
        cand = line.strip()
        if not cand:
            continue
        cand = re.sub(r"^(folder\s*name|category|label|title)\s*[:\-]\s*", "", cand, flags=re.IGNORECASE)
        cand = re.sub(r"^[\-\*\d\.\)\s]+", "", cand)
        cand = cand.strip(" \t\r\n\"'`*#.:;!")
        if not cand:
            continue
        if cand.lower() in generic:
            continue
        return cand[:40]
    return ""


def _query_ollama_vlm(endpoint: str, model: str, image_paths: List[str]) -> str:
    try:
        import httpx  # type: ignore

        encoded = []
        for p in image_paths:
            b64 = _encode_vlm_image(p)
            if b64:
                encoded.append(b64)
        if not encoded:
            return ""
        resp = httpx.post(
            f"{endpoint.rstrip('/')}/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "These photos belong together in one album. Reply with ONLY a specific 1-3 word "
                            "folder name describing what they show (e.g. 'Beach Sunset', 'Family Dinners', "
                            "'Golden Retriever', 'Receipts'). No quotes, no explanation, and avoid generic words "
                            "like Photos or Misc."
                        ),
                        "images": encoded,
                    }
                ],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        data = resp.json()
        raw_content = data.get("message", {}).get("content", "") or data.get("response", "")
        return _clean_vlm_label(raw_content)
    except Exception:
        return ""


app = create_app()
