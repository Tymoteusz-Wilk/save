"""
CLIP-based frame retrieval utilities for VideoAgent.

Computes CLIP image/text embeddings on the fly and retrieves the most
similar frame in each candidate segment for a given text description.
Supports on-disk caching of per-video image embeddings.
"""

import gc
import torch
import numpy as np
import open_clip
import psutil
import os
from tqdm import tqdm

from typing import List, Dict, Optional
from pathlib import Path
from PIL import Image
from decord import VideoReader as _VideoReader, cpu as _cpu


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2


# ---------------------------------------------------------------------------
# Lazy-loaded singleton so the model is only downloaded / moved to GPU once.
# ---------------------------------------------------------------------------
_clip_model = None
_clip_preprocess = None
_clip_tokenizer = None
_clip_device = None

CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"


def _load_clip():
    global _clip_model, _clip_preprocess, _clip_tokenizer, _clip_device
    if _clip_model is not None:
        return

    _clip_device = "cuda" if torch.cuda.is_available() else "cpu"
    _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, device=_clip_device
    )
    _clip_tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    _clip_model.eval()
    print(f"[clip_utils] Loaded {CLIP_MODEL_NAME} ({CLIP_PRETRAINED}) on {_clip_device}")


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_text_embeddings(texts: List[str]) -> np.ndarray:
    """Return L2-normalised CLIP text embeddings  (N, D)."""
    _load_clip()
    tokens = _clip_tokenizer(texts).to(_clip_device)
    embeddings = _clip_model.encode_text(tokens)
    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
    return embeddings.cpu().numpy()


@torch.no_grad()
def get_image_embeddings(images: List[Image.Image]) -> np.ndarray:
    """Return L2-normalised CLIP image embeddings  (N, D)."""
    _load_clip()
    batch = torch.stack([_clip_preprocess(img) for img in images]).to(_clip_device)
    embeddings = _clip_model.encode_image(batch)
    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
    return embeddings.cpu().numpy()


# ---------------------------------------------------------------------------
# Per-video embedding cache  (stores the full-video embedding matrix on disk)
# ---------------------------------------------------------------------------

def _cache_path(cache_dir: Path, video_id: str) -> Path:
    """Return the .npy path for a video's cached CLIP embeddings."""
    return cache_dir / f"{video_id}.npy"


CHECKPOINT_EVERY = 8   # save a partial checkpoint every N batches (~512 frames)


def get_video_embeddings(
    video_path: Path,
    cache_dir: Optional[Path] = None,
) -> np.ndarray:
    """
    Return L2-normalised CLIP image embeddings for *every* frame in the video.

    If *cache_dir* is given the result is saved to / loaded from
    ``<cache_dir>/<stem>.npy`` so subsequent calls are free.
    A ``<stem>.part.npy`` checkpoint is written every
    ``CHECKPOINT_EVERY`` batches so a crash can resume mid-video.
    """
    video_id = Path(video_path).stem

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        npy_path = _cache_path(cache_dir, video_id)
        if npy_path.exists():
            return np.load(npy_path)

    _load_clip()

    # One throw-away reader just to get the frame count.
    _tmp_vr = _VideoReader(str(video_path), ctx=_cpu(0), num_threads=1)
    num_frames = len(_tmp_vr)
    del _tmp_vr

    # Resume from checkpoint if one exists
    ckpt_path = (cache_dir / f"{video_id}.part.npy") if cache_dir is not None else None
    resume_frames = 0
    full_emb = None
    if ckpt_path is not None and ckpt_path.exists():
        ckpt = np.load(ckpt_path)
        resume_frames = ckpt.shape[0]
        full_emb = ckpt          # will be extended in-place once D is known
        print(f"[clip_utils] Resuming {video_id} from checkpoint ({resume_frames}/{num_frames} frames done)")

    # Process in batches to avoid OOM on long videos.
    # A fresh VideoReader is created per batch and immediately destroyed so
    # that decord's C++ frame cache (inside the handle) is freed each time.
    BATCH = 64
    n_batches_total = (num_frames + BATCH - 1) // BATCH
    frames_done = resume_frames
    for batch_idx, start in enumerate(tqdm(range(resume_frames, num_frames, BATCH), desc=f"CLIP encode {video_id}", total=n_batches_total, initial=resume_frames // BATCH)):
        end = min(start + BATCH, num_frames)
        _fresh_vr = _VideoReader(str(video_path), ctx=_cpu(0), num_threads=1)
        raw_frames = _fresh_vr.get_batch(list(range(start, end))).asnumpy()
        del _fresh_vr
        images = [Image.fromarray(raw_frames[i]).convert("RGB") for i in range(len(raw_frames))]
        del raw_frames
        batch_emb = get_image_embeddings(images)   # (B, D)
        del images
        gc.collect()

        # Pre-allocate output array on first batch (now D is known)
        if full_emb is None:
            full_emb = np.empty((num_frames, batch_emb.shape[1]), dtype=batch_emb.dtype)
        elif full_emb.shape[0] != num_frames:
            # Checkpoint was loaded but array needs to be extended to full size
            extended = np.empty((num_frames, full_emb.shape[1]), dtype=full_emb.dtype)
            extended[:resume_frames] = full_emb
            full_emb = extended

        full_emb[start:end] = batch_emb
        frames_done = end
        print(f"[clip_utils] batch {batch_idx+1}/{n_batches_total} frames {start}-{end-1}/{num_frames-1}  RSS {_rss_mb():.1f} MB")

        # Periodic checkpoint — save only the filled slice, no extra copy
        if ckpt_path is not None and (batch_idx + 1) % CHECKPOINT_EVERY == 0:
            np.save(ckpt_path, full_emb[:frames_done])

    if cache_dir is not None:
        np.save(npy_path, full_emb)
        print(f"[clip_utils] Cached {video_id} embeddings → {npy_path}  ({full_emb.shape})")
        if ckpt_path is not None and ckpt_path.exists():
            ckpt_path.unlink()

    return full_emb


# ---------------------------------------------------------------------------
# Segment-level frame retrieval  (mirrors VideoAgent logic)
# ---------------------------------------------------------------------------

def frame_retrieval_seg(
    descriptions: List[Dict],
    sample_idx: List[int],
    video_path: Path,
    cache_dir: Optional[Path] = None,
) -> List[int]:
    """
    For each entry in *descriptions* find the best-matching frame inside the
    corresponding segment of the video.

    Parameters
    ----------
    descriptions : list[dict]
        Each dict must contain ``segment_id`` (1-based, str or int) and
        ``description`` (str).
    sample_idx : list[int]
        Frame indices of the uniformly sampled key-frames that define
        segment boundaries.  Segment *k* (1-based) spans frames
        ``sample_idx[k-1]`` to ``sample_idx[k]`` (exclusive).
    video_path : Path
        Path to the video file.
    cache_dir : Path, optional
        Directory where per-video ``.npy`` embedding files are stored.
        If given, embeddings are loaded from / saved to this directory.

    Returns
    -------
    list[int]
        One frame index per description entry (the best match inside
        that segment).
    """
    _load_clip()

    # ---- 1.  Text embeddings for all descriptions --------------------------
    texts = [d["description"] for d in descriptions]
    text_emb = get_text_embeddings(texts)          # (N_desc, D)

    # ---- 2.  Full-video image embeddings (cached on disk) ------------------
    full_emb = get_video_embeddings(video_path, cache_dir)  # (num_frames, D)

    # ---- 3.  Similarity + argmax per description within its segment --------
    result_indices: List[int] = []
    for i, desc in enumerate(descriptions):
        seg_id = int(desc["segment_id"])

        seg_start = sample_idx[seg_id - 1]
        seg_end = sample_idx[seg_id]

        seg_emb = full_emb[seg_start+1:seg_end]  # slice from cached matrix

        if seg_emb.shape[0] == 0:
            result_indices.append(seg_start)
            continue

        sim = text_emb[i] @ seg_emb.T              # (n_frames,)
        best_offset = int(sim.argmax())
        result_indices.append(seg_start + 1+ best_offset)

    return result_indices
