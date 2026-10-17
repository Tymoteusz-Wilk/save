import json
import os
from decord import VideoReader, cpu
import re
import io
from PIL import Image
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


from tqdm import tqdm

from .vsibench_utils import format_vsibench_question
from .video_utils import load_transcript_file_range

@dataclass
class DatasetConfig:
    """Dataset-agnostic configuration for the evaluation loop."""
    dataset_json: Path           # Path to the dataset annotation file
    video_dir: Path              # Directory containing raw video files
    video_mp4_dir: Path          # Directory containing converted mp4 files
    asr_dir: Path                # Directory containing ASR JSON files
    load_dataset: Callable       # fn(dataset_json) -> List[normalized_sample_dicts]
    metrics_fn: Optional[Callable] = field(default=None)
    # Optional: fn(results) -> dict of custom metrics (e.g. VSIBench MCA+NA split).
    # When set, replaces the default "accuracy" field in the saved JSON.


# ---------------------------------------------------------------------------
# Minerva
# ---------------------------------------------------------------------------

def _load_minerva(dataset_json: Path) -> List[Dict[str, Any]]:
    with open(dataset_json, "r", encoding="utf-8") as f:
        return json.load(f)


def minerva_config(root: Path) -> DatasetConfig:
    """DatasetConfig for the Minerva dataset."""
    video_dir = root / "Videos"
    return DatasetConfig(
        dataset_json=root / "minerva.json",
        video_dir=video_dir,
        video_mp4_dir=root / "Videos_mp4",
        asr_dir=video_dir / "asr_json",
        load_dataset=_load_minerva,
    )


def synthetic_config(root: Path) -> DatasetConfig:
    """DatasetConfig for the Minerva dataset."""
    video_dir = root / "Videos"
    return DatasetConfig(
        dataset_json=root / "dataset.json",
        video_dir=video_dir,
        video_mp4_dir=video_dir,
        asr_dir=None,
        load_dataset=_load_minerva,
    )



# ---------------------------------------------------------------------------
# LVBench
# ---------------------------------------------------------------------------

def _parse_lvbench_question(raw_question: str) -> Tuple[str, List[str]]:
    """
    Split an LVBench question string into (question_text, [choiceA, choiceB, choiceC, choiceD]).

    LVBench embeds choices directly in the question:
        "What year appears...?\n(A) 1633\n(B) 1366\n(C) 1363\n(D) 1636"
    """
    parts = re.split(r'\n\(A\)', raw_question, maxsplit=1)
    if len(parts) != 2:
        raise ValueError(f"Couldn't parse LVBench question. {raw_question}")

    question_text = parts[0].strip()
    choices_block = "(A)" + parts[1]

    choices = ["", "", "", ""]
    labels = ["A", "B", "C", "D"]
    for i, label in enumerate(labels):
        next_label = labels[i + 1] if i + 1 < len(labels) else None
        if next_label:
            m = re.search(rf'\({label}\)(.*?)\({next_label}\)', choices_block, re.DOTALL)
        else:
            m = re.search(rf'\({label}\)(.*)', choices_block, re.DOTALL)
        if m:
            choices[i] = m.group(1).strip()

    return question_text, choices


def _load_lvbench(dataset_json: Path) -> List[Dict[str, Any]]:
    """Load LVBench JSONL, flatten per-video QA pairs into individual samples."""
    samples = []
    with open(dataset_json, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            video_id = entry["key"]
            for qa in entry.get("qa", []):
                question_text, choices = _parse_lvbench_question(qa["question"])
                letter_to_int = {"A": 0, "B": 1, "C": 2, "D": 3}
                answer_id = letter_to_int.get(qa["answer"].strip().upper(), 0)

                sample = {
                    "key": str(qa["uid"]),
                    "video_id": video_id,
                    "question": question_text,
                    "answer_id": answer_id,
                    "answer_choice_0": choices[0],
                    "answer_choice_1": choices[1],
                    "answer_choice_2": choices[2],
                    "answer_choice_3": choices[3],
                    "answer_choice_4": "",   # Pad to 5 for compatibility
                    # Preserve extra metadata
                    "question_type": qa.get("question_type", []),
                    "time_reference": qa.get("time_reference", ""),
                }
                samples.append(sample)
    return samples


def lvbench_config(root: Path) -> DatasetConfig:
    """DatasetConfig for the LVBench dataset."""
    video_dir = root / "Videos"
    return DatasetConfig(
        dataset_json=root / "video_info.meta.jsonl",
        video_dir=video_dir,
        video_mp4_dir=root / "Videos_mp4",
        asr_dir=video_dir / "asr_json",
        load_dataset=_load_lvbench,
    )


def _load_egoschema(dataset_json: Path):
    samples = []
    with open(dataset_json, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    
    for sample in dataset:
        choices = []
        for option in sample["option"]:
            choices.append(option[3:])

        curr_sample = {
            "key": sample["question_idx"],
            "video_id": sample["video_idx"],
            "question": sample["question"],
            "answer_id": int(sample["answer"]),
            "answer_choice_0": choices[0],
            "answer_choice_1": choices[1],
            "answer_choice_2": choices[2],
            "answer_choice_3": choices[3],
            "answer_choice_4": choices[4],
            "question_type": "Egocentric"
        }

        samples.append(curr_sample)

    return samples


def egoschema_config(root: Path) -> DatasetConfig:
    """DatasetConfig for the EgoSchema dataset."""
    video_dir = root / "Videos"
    return DatasetConfig(
        dataset_json=root / "egoschema.json",
        video_dir=video_dir,
        video_mp4_dir=video_dir,
        asr_dir=None,
        load_dataset=_load_egoschema,
    )


# ---------------------------------------------------------------------------
# VSIBench
# ---------------------------------------------------------------------------

def _load_vsibench(dataset_json: Path) -> List[Dict[str, Any]]:
    with open(dataset_json, "r") as f:
        data = [json.loads(line) for line in f]

    samples = []
    for row in data:
        options = row["options"] if row["options"] is not None else []
        is_na = len(options) == 0
        if is_na:
            answer_id = -1
        else:
            gt = row["ground_truth"]
            answer_id = ord(gt) - ord('A')
        sample = {
            "key": str(row["id"]),
            "video_id": row["scene_name"],
            "question": row["question"],
            "question_type": row["question_type"],
            "answer_id": answer_id,
            "answer_choice_0": options[0] if len(options) > 0 else "",
            "answer_choice_1": options[1] if len(options) > 1 else "",
            "answer_choice_2": options[2] if len(options) > 2 else "",
            "answer_choice_3": options[3] if len(options) > 3 else "",
            "answer_choice_4": "",
            "ground_truth_text": str(row["ground_truth"]),
            "is_na_task": is_na,
            "dataset_source": row["dataset"],
        }
        samples.append(sample)

    # Keep only the first 50 samples per metrics-level task type.
    # The three direction subtypes are merged into one bucket (matching vsibench_metrics_fn).
    from .vsibench_utils import _DIR_SUBTYPES
    SUBSET_PER_TYPE = 50
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for s in samples:
        bucket = "object_rel_direction" if s["question_type"] in _DIR_SUBTYPES else s["question_type"]
        by_type.setdefault(bucket, []).append(s)
    samples = [s for bucket in by_type.values() for s in bucket[:SUBSET_PER_TYPE]]

    return samples


def vsibench_config(root: Path) -> DatasetConfig:
    """DatasetConfig for the VSIBench dataset."""
    from .vsibench_utils import vsibench_metrics_fn
    video_dir = root / "Videos"
    return DatasetConfig(
        dataset_json=root / "test.jsonl",
        video_dir=video_dir,
        video_mp4_dir=video_dir,  # no separate mp4 dir for VSIBench
        asr_dir=None,
        load_dataset=_load_vsibench,
        metrics_fn=vsibench_metrics_fn,
    )


# ---------------------------------------------------------------------------
# Shared video-finding helper
# ---------------------------------------------------------------------------

def find_video_file(video_dir: Path, video_mp4_dir: Path, sample: dict) -> Path:
    """Find a video file by ID, preferring converted mp4 over raw files."""
    if "dataset_source" in sample:
        video_dir = video_dir / sample["dataset_source"]
        video_mp4_dir = video_dir / sample["dataset_source"]

    video_id = sample["video_id"]
    # Always prefer a converted mp4 first (smaller, universally supported)
    mp4_converted = video_mp4_dir / f"{video_id}.mp4"
    if mp4_converted.exists():
        return mp4_converted
    for ext in [".mp4", ".mkv", ".webm"]:
        video_path = video_dir / f"{video_id}{ext}"
        if video_path.exists():
            return video_path
    raise FileNotFoundError(f"Video not found for {video_id}")


# ---------------------------------------------------------------------------
# Generic evaluation loop
# ---------------------------------------------------------------------------

def _valid_results(results: List[Dict]) -> List[Dict]:
    """Return results that are neither errors nor missing-video placeholders."""
    return [r for r in results if "error" not in r and r.get("response") != "VIDEO_NOT_FOUND"]


def run_evaluation_without_timestamps(
    dataset_config: DatasetConfig,
    output_dir: Optional[Path],
    process_sample_fn: Callable[[Dict, Path, Path, str], Dict],
    model_name: str,
    eval_range: Optional[Tuple[int, int]] = None,
    eval_indices: Optional[List[int]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Dataset-agnostic evaluation loop with checkpoint/retry support.

    Args:
        dataset_config: DatasetConfig describing dataset paths and loader.
        output_dir: Where to save results (None to skip saving).
        process_sample_fn: fn(sample, video_path, asr_dir) -> result dict.
            'sample' contains Minerva-compatible fields (key, video_id, question,
            answer_id, answer_choice_0..4).
        model_name: Model identifier written into the results JSON.
        eval_range: Optional (start, stop) to evaluate only a subset.
        eval_indices: Optional list of indices to evaluate only specific samples.
            If provided, takes precedence over eval_range.
        extra_metadata: Optional extra fields to include in the results JSON.
    """
    print(f"Loading dataset from {dataset_config.dataset_json}")
    dataset = dataset_config.load_dataset(dataset_config.dataset_json)
    print(f"Total samples: {len(dataset)}")
    print(f"Model: {model_name}")

    processed_keys: set = set()
    results: List[Dict] = []
    results_to_rerun_indices: List[int] = []

    results_file: Optional[Path] = None

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        results_file = output_dir / "evaluation_results.json"

    if results_file and results_file.exists():
        print("Found existing results file, loading checkpoint...")
        try:
            with open(results_file, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            results = existing_data.get("results", [])

            print(f"Analyzing {len(results)} existing entries...")
            for i, r in enumerate(results):
                is_video_missing = r.get("response") == "VIDEO_NOT_FOUND"
                has_error = "error" in r

                if is_video_missing:
                    processed_keys.add(r["key"])
                elif has_error:
                    results_to_rerun_indices.append(i)
                else:
                    processed_keys.add(r["key"])

            print(
                f"Checkpoint: {len(processed_keys)} valid/permanent-error, "
                f"{len(results_to_rerun_indices)} queued for re-run."
            )
        except Exception as e:
            print(f"Error loading checkpoint, aborting: {e}")
            return

    elif not results_file:
        print("No output directory specified — results will not be saved.")

    def save_results():
        if output_dir is None or results_file is None:
            return
        valid = _valid_results(results)
        if dataset_config.metrics_fn is not None:
            metrics = dataset_config.metrics_fn(results)
        else:
            correct = sum(r["correct"] for r in valid)
            metrics = {"accuracy": (correct / len(valid) * 100) if valid else 0.0}

        metadata = {
            "model": model_name,
            "total_samples": len(dataset),
            "evaluated_samples": len(valid),
            **metrics,
            **(extra_metadata or {}),
            "results": results,
        }
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    if eval_indices is not None:
        subset = [dataset[i] for i in eval_indices]
    else:
        start, stop = eval_range or (0, len(dataset))
        subset = dataset[start:stop]

    key_to_result_idx = {r["key"]: i for i, r in enumerate(results)}
    keys_to_retry = {results[i]["key"] for i in results_to_rerun_indices}

    for sample in tqdm(subset, desc="Evaluating"):
        sample_key = sample["key"]
        is_retry = sample_key in keys_to_retry
        is_new = sample_key not in processed_keys and not is_retry

        if not (is_retry or is_new):
            continue

        video_id = sample["video_id"]
        try:
            video_path = find_video_file(
                dataset_config.video_dir, dataset_config.video_mp4_dir, sample
            )

            if not sample.get("is_na_task", False):
                answer_choices = [sample[f"answer_choice_{i}"] for i in range(5) if sample.get(f"answer_choice_{i}")]
                formatted_question = f"{sample['question']}\n\nAnswer choices:\n"
                for i, choice in enumerate(answer_choices):
                    formatted_question += f"({i}) {choice}\n"
            else:
                formatted_question = format_vsibench_question(sample["question"], sample)

            result = process_sample_fn(sample, video_path, dataset_config.asr_dir, formatted_question)
        except FileNotFoundError as e:
            print(f"Skipping {video_id}: {e}")
            result = {
                "key": sample_key, "video_id": video_id,
                "correct_answer": sample["answer_id"],
                "predicted_answer": -1, "correct": 0.0,
                "response": "VIDEO_NOT_FOUND", "error": str(e),
            }
        except Exception as e:
            tb = traceback.format_exc()
            print(f"Error processing {video_id}:\n{tb}")
            result = {
                "key": sample_key, "video_id": video_id,
                "correct_answer": sample["answer_id"],
                "predicted_answer": -1, "correct": 0.0,
                "response": "ERROR", "error": f"{type(e).__name__}: {e}",
                "traceback": tb,
            }

        if is_retry:
            results[key_to_result_idx[sample_key]] = result
        else:
            results.append(result)

        save_results()

    valid = _valid_results(results)
    if valid:
        print(f"\n{'='*50}")
        print(f"Final Results:")
        print(f"Total evaluated: {len(valid)}")
        if dataset_config.metrics_fn is not None:
            for k, v in dataset_config.metrics_fn(results).items():
                print(f"  {k}: {v}")
        else:
            correct = sum(r["correct"] for r in valid)
            print(f"Accuracy: {correct / len(valid) * 100:.2f}%")
        print(f"{'='*50}")

    save_results()
    if output_dir is not None:
        print(f"\nResults saved to {results_file}")
    else:
        print("\nEvaluation complete (results not saved).")


class VideoEnvironment:
    """Handles video file interaction (The 'Environment' E)."""

    def __init__(self, path: Path, asr_file: Path):
        self.path = path
        self.asr_file = asr_file
        self._validate_and_extract_info()

    def _validate_and_extract_info(self):
        """Validate video and extract basic info (fps, total_frames)."""
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Video file not found: {self.path}")

        vr = VideoReader(str(self.path), ctx=cpu(0))
        try:
            self.fps = vr.get_avg_fps()
            self.total_frames = len(vr)
        except Exception as e:
            raise ValueError(f"Could not open video: {self.path}. Error: {e}")
        finally:
            del vr

    def get_timestamp(self, frame_idx: int) -> float:
        """Compute timestamp for a given frame index."""
        return frame_idx / self.fps

    def get_frame_bytes(self, frame_idx: int) -> Optional[bytes]:
        """Returns the raw JPEG bytes for a given frame index."""
        # Validate index
        if frame_idx < 0 or frame_idx >= self.total_frames:
            return None

        try:
            # Use decord to read the frame (returns RGB numpy array)
            vr = VideoReader(str(self.path), ctx=cpu(0))
            frame_array = vr[frame_idx].asnumpy()  # RGB format
            
            # Convert to PIL Image (handles RGB natively)
            frame = Image.fromarray(frame_array).convert("RGB")

            # Encode to JPEG
            buffer = io.BytesIO()
            frame.save(buffer, format='JPEG')
            return buffer.getvalue()
        except Exception as e:
            print(f"Error reading frame {frame_idx}: {e}")
            return None


    def get_frame_at(self, frame_idx: int) -> Optional[Image.Image]:
        if frame_idx < 0 or frame_idx >= self.total_frames:
            return None

        reader = VideoReader(str(self.path), ctx=cpu(0), num_threads=1)
        try:
            frame_array = reader[frame_idx].asnumpy()  # RGB format
            
            # Convert to PIL Image (handles RGB natively)
            return Image.fromarray(frame_array)
        except Exception as e:
            print(f"Error reading frame {frame_idx}: {e}")
            return None
        finally:
            del reader

    def get_frames_at(self, frame_indices: list[int]) -> list[Image.Image]:
        if not frame_indices:
            return []

        reader = VideoReader(str(self.path), ctx=cpu(0), num_threads=1)
        try:
            arrays = reader.get_batch(frame_indices).asnumpy()
            return [
                Image.fromarray(array).copy()
                for array in arrays
            ]
        finally:
            del reader
        
    
    def get_transcript_at(self, frame_idx: int) -> str:
        """Get transcript text near the given frame index."""
        if not self.asr_file or not self.asr_file.exists():
            return None

        timestamp = frame_idx / self.fps

        return load_transcript_file_range(self.asr_file, (timestamp - 1, timestamp + 1), include_timestamps=True)

    def get_frames_in_range(self, start: int, end: int, n: int) -> List[Tuple[int, float, Optional[bytes]]]:
        """Returns up to n evenly spaced frames between start and end (inclusive)."""
        start = max(0, min(start, self.total_frames - 1))
        end = max(0, min(end, self.total_frames - 1))
        if start > end:
            start, end = end, start

        if start == end or n == 1:
            indices = [start]
        else:
            step = (end - start) / (n - 1)
            indices = sorted(set(round(start + i * step) for i in range(n)))

        return [(idx, self.get_timestamp(idx), self.get_frame_bytes(idx)) for idx in indices]

    def _uniformly_sample_items(self, items: List, max_items: int) -> List:
        """Return at most max_items items, uniformly sampled while preserving order."""
        if len(items) <= max_items:
            return items

        step = (len(items) - 1) / (max_items - 1)
        selected_positions = [round(i * step) for i in range(max_items)]
        return [items[pos] for pos in selected_positions]

    def _get_scene_detector(self, granularity: str):
        """Create a ContentDetector for the requested scene granularity."""
        from scenedetect import ContentDetector

        granularity = granularity.lower()
        if granularity == "high":
            return ContentDetector(threshold=12.0)
        if granularity == "medium":
            return ContentDetector()
        if granularity == "low":
            return ContentDetector(threshold=40.0)
        raise ValueError(f"Invalid granularity '{granularity}'. Use high, medium, or low.")

    def _detect_scene_middle_indices(
        self,
        start: int,
        end: int,
        max_scenes: int = 10,
        granularity: str = "medium",
    ) -> Tuple[List[int], Optional[Dict[str, int]]]:
        """Detect scenes in a frame range and return each selected scene's middle frame."""
        start = max(0, min(start, self.total_frames - 1))
        end = max(0, min(end, self.total_frames - 1))
        if start > end:
            start, end = end, start

        if start == end:
            return [start], None

        try:
            from scenedetect import detect
            detector = self._get_scene_detector(granularity)
        except ImportError as e:
            raise ImportError(
                "PySceneDetect is required for range queries. Install it in the Gemini venv with "
                "`Evaluation/gemini/bin/python -m pip install 'scenedetect[opencv]'`."
            ) from e

        scenes = detect(
            str(self.path),
            detector,
            start_time=start,
            end_time=end + 1,
            start_in_scene=True,
        )
        if not scenes:
            return [round((start + end) / 2)], {
                "detected_scenes": 1,
                "selected_scenes": 1,
                "omitted_scenes": 0,
            }

        selected_scenes = self._uniformly_sample_items(scenes, max_scenes)
        metadata = {
            "detected_scenes": len(scenes),
            "selected_scenes": len(selected_scenes),
            "omitted_scenes": max(0, len(scenes) - len(selected_scenes)),
        }
        indices = []
        seen = set()
        for scene_start, scene_end in selected_scenes:
            scene_start_idx = max(start, min(scene_start.get_frames(), end))
            scene_end_idx = max(start, min(scene_end.get_frames() - 1, end))
            if scene_end_idx < scene_start_idx:
                scene_end_idx = scene_start_idx
            mid_idx = round((scene_start_idx + scene_end_idx) / 2)
            if mid_idx not in seen:
                indices.append(mid_idx)
                seen.add(mid_idx)

        return indices, metadata

    def get_scene_middle_frames_in_range(
        self,
        start: int,
        end: int,
        max_scenes: int = 10,
        granularity: str = "medium"
    ) -> Tuple[List[Tuple[int, float, Optional[bytes]]], Dict[str, int]]:
        """Segment the range and return the middle frame from each selected scene."""
        indices, metadata = self._detect_scene_middle_indices(
            start,
            end,
            max_scenes=max_scenes,
            granularity=granularity,
        )

        if metadata is None:
            metadata = {
                "detected_scenes": len(indices),
                "selected_scenes": len(indices),
                "omitted_scenes": 0,
            }

        metadata["sampled_frames"] = len(indices)

        return [
            (idx, self.get_timestamp(idx), self.get_frame_bytes(idx))
            for idx in indices
        ], metadata

    def get_transcript_range(self, start_idx: int, end_idx: int) -> str:
        """Get transcript text covering the full range between two frame indices."""
        if not self.asr_file or not self.asr_file.exists():
            return None
        start_ts = start_idx / self.fps
        end_ts = end_idx / self.fps
        return load_transcript_file_range(self.asr_file, (start_ts - 2, end_ts + 2), include_timestamps=True)

    @property
    def duration(self) -> float:
        """Total video duration in seconds."""
        return self.total_frames / self.fps if self.total_frames > 0 else 0.0

    @property
    def total_indices(self) -> int:
        """Total number of frames available."""
        return self.total_frames
