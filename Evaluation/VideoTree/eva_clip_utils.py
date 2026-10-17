"""
EVA-CLIP-8B based frame retrieval utilities for VideoTree.

Computes EVA-CLIP image/text embeddings on the fly and retrieves the most
similar frame in each candidate segment for a given text description.
Supports on-disk caching of per-video image embeddings.
"""

from __future__ import annotations

import gc
import os
from contextlib import nullcontext
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from decord import VideoReader as _VideoReader, cpu as _cpu
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, CLIPImageProcessor


# ---------------------------------------------------------------------------
# Lazy-loaded singleton so the model is only downloaded / moved to GPU once.
# ---------------------------------------------------------------------------
_eva_model = None
_eva_image_processor = None
_eva_tokenizer = None
_eva_device = None

EVA_CLIP_MODEL_NAME = os.environ.get("EVA_CLIP_MODEL_NAME", "BAAI/EVA-CLIP-8B")
EVA_CLIP_IMAGE_PROCESSOR = "openai/clip-vit-large-patch14"
EVA_CLIP_BATCH_SIZE = int(os.environ.get("EVA_CLIP_BATCH_SIZE", "32"))


def _inference_autocast():
    if _eva_device == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _normalise_l2(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _fix_vision_position_ids(model: torch.nn.Module, device: str) -> None:
    """
    Some EVA-CLIP checkpoints can surface an invalid `vision_model.embeddings.position_ids`
    buffer at runtime (e.g., out-of-range values), which triggers CUDA index asserts.
    Rebuild it deterministically to [0, ..., num_positions-1].
    """
    try:
        emb = model.vision_model.embeddings
        pos_emb = emb.position_embedding
        num_positions = int(pos_emb.num_embeddings)
        expected = torch.arange(num_positions, dtype=torch.long, device=device).unsqueeze(0)

        current = getattr(emb, "position_ids", None)
        needs_fix = True
        if isinstance(current, torch.Tensor):
            cur_cpu = current.detach().to("cpu", dtype=torch.long)
            needs_fix = (
                tuple(cur_cpu.shape) != tuple(expected.shape)
                or int(cur_cpu.min().item()) < 0
                or int(cur_cpu.max().item()) >= num_positions
            )

        if needs_fix:
            emb.register_buffer("position_ids", expected, persistent=False)
            print("[eva_clip_utils] Reinitialized invalid vision position_ids buffer.")
        else:
            emb.position_ids = current.to(device=device, dtype=torch.long)
    except Exception as e:
        print(f"[eva_clip_utils] Warning: could not validate/fix position_ids ({e}).")


def _load_eva_clip():
    global _eva_model, _eva_image_processor, _eva_tokenizer, _eva_device
    if _eva_model is not None:
        return

    _eva_device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if _eva_device == "cuda" else torch.float32

    _eva_image_processor = CLIPImageProcessor.from_pretrained(EVA_CLIP_IMAGE_PROCESSOR)

    try:
        _eva_model = AutoModel.from_pretrained(
            EVA_CLIP_MODEL_NAME,
            trust_remote_code=True,
            dtype=torch_dtype,
        ).to(_eva_device).eval()
    except TypeError:
        # Backward compatibility with transformers versions that use torch_dtype.
        _eva_model = AutoModel.from_pretrained(
            EVA_CLIP_MODEL_NAME,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        ).to(_eva_device).eval()

    _fix_vision_position_ids(_eva_model, _eva_device)


    print(f"[eva_clip_utils] Loaded {EVA_CLIP_MODEL_NAME} on {_eva_device}")


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_image_embeddings(images: List[Image.Image]) -> np.ndarray:
    """Return L2-normalised EVA-CLIP image embeddings  (N, D)."""
    _load_eva_clip()
    if not images:
        return np.empty((0, 0), dtype=np.float32)

    model_dtype = next(_eva_model.parameters()).dtype
    micro_batch = max(1, min(EVA_CLIP_BATCH_SIZE, len(images)))
    all_embs: List[np.ndarray] = []

    n_steps = (len(images) + micro_batch - 1) // micro_batch
    for start in tqdm(
        range(0, len(images), micro_batch),
        desc="EVA preprocess+encode",
        total=n_steps,
        leave=False,
    ):
        end = min(start + micro_batch, len(images))
        chunk = images[start:end]

        image_tensors = _eva_image_processor(images=chunk, return_tensors="pt").pixel_values
        image_tensors = image_tensors.to(_eva_device, dtype=model_dtype)

        with _inference_autocast():
            chunk_emb = _eva_model.encode_image(image_tensors)

        chunk_emb = _normalise_l2(chunk_emb.float())
        all_embs.append(chunk_emb.cpu().numpy())

    return np.concatenate(all_embs, axis=0)


# ---------------------------------------------------------------------------
# Per-video embedding cache  (stores the full-video embedding matrix on disk)
# ---------------------------------------------------------------------------

def _cache_path(cache_dir: Path, video_id: str) -> Path:
    """Return the .npy path for a video's cached EVA-CLIP embeddings."""
    return cache_dir / f"{video_id}.npy"


def get_video_embeddings(
    video_path: Path,
    cache_dir: Optional[Path] = None,
) -> np.ndarray:
    """
    Return L2-normalised EVA-CLIP image embeddings for *every* frame in the video.

    If *cache_dir* is given the result is saved to / loaded from
    ``<cache_dir>/<stem>.npy`` so subsequent calls are free.
    """
    video_id = Path(video_path).stem

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        npy_path = _cache_path(cache_dir, video_id)
        if npy_path.exists():
            return np.load(npy_path)

    _load_eva_clip()

    _tmp_vr = _VideoReader(str(video_path), ctx=_cpu(0), num_threads=1)
    num_frames = len(_tmp_vr)
    del _tmp_vr

    # Pre-allocate output array after the first batch (D is unknown until then).
    # A fresh VideoReader is created per batch and immediately destroyed so that
    # decord's C++ frame cache (inside the handle) is freed each time.
    full_emb: Optional[np.ndarray] = None

    n_batches = (num_frames + EVA_CLIP_BATCH_SIZE - 1) // EVA_CLIP_BATCH_SIZE
    for start in tqdm(
        range(0, num_frames, EVA_CLIP_BATCH_SIZE),
        desc=f"EVA-CLIP encode {video_id}",
        total=n_batches,
    ):
        end = min(start + EVA_CLIP_BATCH_SIZE, num_frames)
        _fresh_vr = _VideoReader(str(video_path), ctx=_cpu(0), num_threads=1)
        raw_frames = _fresh_vr.get_batch(list(range(start, end))).asnumpy()
        del _fresh_vr
        images = [Image.fromarray(raw_frames[i]).convert("RGB") for i in range(len(raw_frames))]
        del raw_frames
        batch_emb = get_image_embeddings(images)
        del images
        gc.collect()

        if full_emb is None:
            full_emb = np.empty((num_frames, batch_emb.shape[1]), dtype=batch_emb.dtype)
        full_emb[start:end] = batch_emb

    if cache_dir is not None:
        np.save(npy_path, full_emb)
        print(f"[eva_clip_utils] Cached {video_id} embeddings -> {npy_path}  ({full_emb.shape})")

    return full_emb
