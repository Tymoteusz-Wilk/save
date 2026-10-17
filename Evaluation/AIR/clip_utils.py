from pathlib import Path
from typing import List
from tqdm import tqdm

import numpy as np
from decord import VideoReader, cpu
from PIL import Image

import torch

import open_clip

CLIP_MODEL = "EVA02-L-14"

BATCH_SIZE = 32

def initialize_clip_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL,
        pretrained="merged2b_s4b_b131k",
        device=device,
    )

    model.eval()
    return model, preprocess, tokenizer


def encode_video_clip(video_path: Path, cache_file: Path, fps: float, model, preprocess) -> dict[int, np.ndarray]:
    if cache_file.exists():
        return np.load(cache_file, allow_pickle=True).item()

    cache_dir: Path  = cache_file.parent
    cache_dir.mkdir(parents=True, exist_ok=True)

    VR = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)

    total_frames = len(VR)
    video_fps = VR.get_avg_fps()

    sample_interval = int(video_fps / fps)
    frame_indices = list(range(0, total_frames, sample_interval))

    if len(frame_indices) == 0 or frame_indices[-1] != total_frames - 1:
        frame_indices.append(total_frames - 1)

    all_frame_embeddings = {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



    for i in tqdm(
        range(0, len(frame_indices), BATCH_SIZE),
        desc="Encoding CLIP frames",
    ):        
        batch_indices = frame_indices[i:i+BATCH_SIZE]
        frames = VR.get_batch(batch_indices).asnumpy()
        pil_images = [Image.fromarray(frame) for frame in frames]

        image_tensors = torch.stack([preprocess(img) for img in pil_images], dim=0).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image_tensors)

            for frame_idx, embedding in zip(batch_indices, image_features):
                all_frame_embeddings[frame_idx] = embedding.cpu().numpy()

    np.save(cache_file, all_frame_embeddings)
    return all_frame_embeddings


def encode_images_clip(images: List[Image.Image], model, preprocess):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_tensors = torch.stack([preprocess(img) for img in images], dim=0).to(device)
    image_features = model.encode_image(image_tensors)

    return image_features


def encode_text_clip(text: str, model, tokenizer):
    text = [text]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    text_tokens = tokenizer(text).to(device)
    text_features = model.encode_text(text_tokens)

    return text_features.to(device)

