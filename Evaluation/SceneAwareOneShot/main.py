import argparse
import sys
from pathlib import Path
import io

import re
import os
from typing import List, Dict, Tuple, Optional
from PIL import Image
from google import genai
from google.genai import types
from decord import VideoReader, cpu

from ..minerva_eval_utils import extract_answer
from ..eval_utils import DatasetConfig, minerva_config, lvbench_config, vsibench_config, egoschema_config, synthetic_config, run_evaluation_without_timestamps
from ..vsibench_utils import extract_na_answer, compute_mra
from ..video_utils import format_timestamp, load_transcript_file_range
from ..gemini_utils import generate_with_retry

# --- Configuration ---
MODEL_ID = "gemini-3-flash-preview"
MAX_SCENES_PER_QUERY = 40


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
        try:
            vr = VideoReader(str(self.path), ctx=cpu(0))
            self.fps = vr.get_avg_fps()
            self.total_frames = len(vr)
        except Exception as e:
            raise ValueError(f"Could not open video: {self.path}. Error: {e}")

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


    def get_transcript_at(self, frame_idx: int) -> str:
        """Get transcript text near the given frame index."""
        if not self.asr_file or not self.asr_file.exists():
            return None

        timestamp = frame_idx / self.fps

        return load_transcript_file_range(self.asr_file, (timestamp - 1, timestamp + 1), include_timestamps=True)

    def _uniformly_sample_items(self, items: List, max_items: int) -> List:
        """Return at most max_items items, uniformly sampled while preserving order."""
        if len(items) <= max_items:
            return items

        step = (len(items) - 1) / (max_items - 1)
        selected_positions = [round(i * step) for i in range(max_items)]
        return [items[pos] for pos in selected_positions]

    def _get_scene_threshold_policy(self, start: int, end: int) -> Dict[str, object]:
        """Return adaptive scene policy from query duration, not model-chosen granularity."""
        duration_sec = abs(end - start) / self.fps if self.fps > 0 else 0.0
        if duration_sec <= 10.0:
            return {
                "range_bucket": "narrow",
                "target_scenes": 6,
                "thresholds": [12.0, 10.0, 8.0, 6.0],
                "high_quality_frames": True,
            }
        if duration_sec <= 60.0:
            return {
                "range_bucket": "short",
                "target_scenes": 12,
                "thresholds": [20.0, 18.0, 16.0, 14.0, 12.0, 10.0],
                "high_quality_frames": False,
            }
        if duration_sec <= 8 * 60.0:
            return {
                "range_bucket": "medium",
                "target_scenes": 25,
                "thresholds": [30.0, 25.0, 20.0, 18.0, 16.0, 14.0, 12.0],
                "high_quality_frames": False,
            }
        return {
            "range_bucket": "broad",
            "target_scenes": 6,
            "thresholds": [40.0, 35.0, 30.0, 25.0, 20.0, 16.0, 12.0, 10.0],
            "high_quality_frames": False,
        }

    def _get_scene_detector(self, threshold: float):
        """Create a ContentDetector for the requested scene threshold."""
        from scenedetect import ContentDetector

        return ContentDetector(threshold=threshold)

    def _detect_scene_middle_indices(
        self,
        start: int,
        end: int,
        max_scenes: int = 10,
    ) -> Tuple[List[int], Optional[Dict[str, object]]]:
        """Detect scenes in a frame range and return each selected scene's middle frame."""
        start = max(0, min(start, self.total_frames - 1))
        end = max(0, min(end, self.total_frames - 1))
        if start > end:
            start, end = end, start

        if start == end:
            return [start], None

        try:
            from scenedetect import detect
        except ImportError as e:
            raise ImportError(
                "PySceneDetect is required for range queries. Install it in the Gemini venv with "
                "`Evaluation/gemini/bin/python -m pip install 'scenedetect[opencv]'`."
            ) from e

        policy = self._get_scene_threshold_policy(start, end)
        target_scenes = min(int(policy["target_scenes"]), max_scenes)
        threshold_attempts = []
        scenes = []
        selected_threshold = None
        selected_scene_count = 1
        for threshold in policy["thresholds"]:
            detected = detect(
                str(self.path),
                self._get_scene_detector(float(threshold)),
                start_time=start,
                end_time=end + 1,
                start_in_scene=True,
            )
            detected_count = len(detected) if detected else 1
            threshold_attempts.append({
                "threshold": float(threshold),
                "detected_scenes": detected_count,
            })
            scenes = detected
            selected_threshold = float(threshold)
            selected_scene_count = detected_count
            if detected_count >= target_scenes:
                break

        if not scenes:
            return [round((start + end) / 2)], {
                "detected_scenes": 1,
                "selected_scenes": 1,
                "omitted_scenes": 0,
                "adaptive_threshold": selected_threshold,
                "target_scenes": target_scenes,
                "threshold_attempts": threshold_attempts,
                "range_bucket": policy["range_bucket"],
                "range_duration_sec": abs(end - start) / self.fps if self.fps > 0 else 0.0,
                "high_quality_frames": policy["high_quality_frames"],
            }

        selected_scenes = self._uniformly_sample_items(scenes, max_scenes)
        metadata = {
            "detected_scenes": selected_scene_count,
            "selected_scenes": len(selected_scenes),
            "omitted_scenes": max(0, len(scenes) - len(selected_scenes)),
            "adaptive_threshold": selected_threshold,
            "target_scenes": target_scenes,
            "threshold_attempts": threshold_attempts,
            "range_bucket": policy["range_bucket"],
            "range_duration_sec": abs(end - start) / self.fps if self.fps > 0 else 0.0,
            "high_quality_frames": policy["high_quality_frames"],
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
    ) -> Tuple[List[Tuple[int, float, Optional[bytes]]], Dict[str, object]]:
        """Segment the range and return the middle frame from each selected scene."""
        start = max(0, min(start, self.total_frames - 1))
        end = max(0, min(end, self.total_frames - 1))
        if start > end:
            start, end = end, start

        indices, metadata = self._detect_scene_middle_indices(
            start,
            end,
            max_scenes=max_scenes,
        )

        if metadata is None:
            metadata = {
                "detected_scenes": len(indices),
                "selected_scenes": len(indices),
                "omitted_scenes": 0,
                "range_bucket": "single_frame",
                "range_duration_sec": 0.0,
                "high_quality_frames": True,
            }

        target_scenes = metadata.get("target_scenes")
        if target_scenes is not None and metadata["detected_scenes"] < target_scenes:
            use_high_quality = bool(metadata.get("high_quality_frames"))
            sample_count = min(max_scenes, max(1, int(target_scenes)))
            detected_scene_middle_frames = len(indices)
            if start == end or sample_count == 1:
                uniform_indices = [start]
            else:
                step = (end - start) / (sample_count - 1)
                uniform_indices = sorted(set(round(start + i * step) for i in range(sample_count)))
            indices = uniform_indices
            frames = [
                (
                    idx,
                    self.get_timestamp(idx),
                    self.get_frame_bytes(idx),
                )
                for idx in indices
            ]
            metadata["sampling_strategy"] = "uniform_target_fallback"
            metadata["detected_scene_middle_frames"] = detected_scene_middle_frames
            metadata["scene_middle_frames"] = 0
            metadata["uniform_frames"] = len(uniform_indices)
            metadata["sampled_frames"] = len(frames)
            metadata["high_quality_frames"] = use_high_quality
            return frames, metadata

        use_high_quality = bool(metadata.get("high_quality_frames"))

        metadata["sampling_strategy"] = "scene_middle"
        metadata["sampled_frames"] = len(indices)
        metadata["high_quality_frames"] = use_high_quality

        return [
            (idx, self.get_timestamp(idx), self.get_frame_bytes(idx))
            for idx in indices
        ], metadata

    @property
    def duration(self) -> float:
        """Total video duration in seconds."""
        return self.total_frames / self.fps if self.total_frames > 0 else 0.0

    @property
    def total_indices(self) -> int:
        """Total number of frames available."""
        return self.total_frames


class SceneAwareOneShotAgent:
    """Select one video range, inspect scene-aware samples, and answer."""

    def __init__(self, config: Dict):
        self.config = config
        self.client = genai.Client(
            api_key=config["api_key"],
            http_options={'api_version': 'v1alpha'}
        )
        self.env = VideoEnvironment(config["video_path"], config["asr_path"])

    def _construct_system_prompt(self, question: str) -> str:
        prompt = f"""You are a Vision Agent.
Your task is to select a single temporal region of the video that is most useful for answering the question. You cannot see the video initially.

You may inspect exactly one video region. Choose the region that is most likely to contain the evidence needed to answer the question. The selected range will be sampled using scene-aware sampling.

Video: {self.env.total_indices} frames, FPS {self.env.fps:.2f}, duration {self.env.duration:.2f}s. Frame indices are original frame numbers from 0 to {self.env.total_indices - 1}; timestamp = index / {self.env.fps:.2f}.

**Thought:** Explain which temporal region is most likely to contain the evidence needed to answer the question.
**Action:** output exactly:
`ACTION: QUERY <start_index> <end_index>`

A QUERY returns selected scene-aware sampled frames from the requested range, not every frame. For broader queried ranges, fine details or brief events may be missed between sampled frames. Choose the temporal range that provides the best evidence for answering the question.

Question: "{question}"
Do not hallucinate.
"""
        return prompt

    def _parse_response(
        self,
        text: str,
    ) -> Tuple[str, Optional[Tuple[int, int]]]:
        """Parses the LLM output for Action."""
        action_type = "UNKNOWN"
        target = None

        action_prefix = r"(?:\*{0,2})ACTION:?(?:\*{0,2})\s*:?\s*(?:\*{0,2})"
        match = re.search(
            action_prefix + r"QUERY\s+(\d+)\s+(\d+)(?:\s+[A-Za-z]+)?(?:\*{0,2})",
            text,
            re.IGNORECASE,
        )
        if match:
            action_type = "QUERY"
            target = (int(match.group(1)), int(match.group(2)))

        print(f"In parse_response: {action_type}, {target}")

        return action_type, target

    def _jpeg_part(self, jpeg_bytes: bytes) -> types.Part:
        """Build an image part from JPEG bytes."""
        return types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")

    def _build_range_selection_contents(self, system_prompt: str) -> List:
        """Build the initial range-selection request."""
        return [types.Part(text=system_prompt)]

    def _build_final_contents(self, observation: list, question: str, is_na: bool = False) -> List:
        """Build a final-answer request from the sampled observations."""
        contents = []

        if is_na:
            final_prompt = f"""You are a video reasoning expert. Your task is to answer the following question using the provided frames and transcript.

Question:
{question}

Output exactly two sections in this order:

Reasoning:
Provide a concise explanation of at most 100 words.

Final Answer: <number>

The Final Answer line must be the last line of the response. The value after the colon must be numeric only, with no units or trailing text. Always complete the Final Answer line. Never answer "I don't know" or "null"; always provide your best guess."""
        else:
            final_prompt = f"""You are a video reasoning expert. Your task is to answer the following question using the provided frames and transcript.

Question:
{question}

Choose one of the listed answer choices. If the evidence is incomplete, choose the most likely option.

Output exactly two sections in this order:

Reasoning:
Provide a concise explanation of at most 100 words.

Final Answer: (X)

The Final Answer line must be the last line of the response. X must be a single digit from the answer choices. Always complete the Final Answer line."""

        contents.append(types.Part(text=final_prompt))
        contents.extend(observation)
        return contents

    def _call_model(
        self,
        contents: List,
        media_resolution: Optional[types.MediaResolution] = types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
    ) -> Tuple[str, Optional[object]]:
        """
        Call the model with generate_content and return (text, usage_metadata).
        """
        response = generate_with_retry(
            self.client,
            self.config["model_id"],
            contents,
            temperature=self.config["temperature"],
            thinking_budget=2048,
            media_resolution=media_resolution
        )

        return (response.text or "").strip(), response.usage_metadata

    def run(self, question: str, verbose=True, is_na: bool = False) -> Tuple[List[str], List[float], Dict]:
        """Run one-shot scene-aware inference.

        Returns:
            Tuple of (response_list, timestamps_used, token_totals)
            - response_list: List of all model responses (thoughts and actions) in chronological order
        """
        print(f"🎬 Starting Scene-Aware One-Shot on: {self.config['video_path']}")
        print(f"❓ Question: {question}")

        # 1. Initialize with system prompt
        system_prompt = self._construct_system_prompt(question)
        if verbose:
            print(f"\n--- 📝 SYSTEM PROMPT (Internal State) ---\n{system_prompt}\n---------------------------------------\n")

        # Collect all responses
        all_responses = []

        # Token tracking lists - track each request separately
        input_tokens_list = []
        output_tokens_list = []
        thoughts_tokens_list = []

        def _add_usage(u):
            nonlocal input_tokens_list, output_tokens_list, thoughts_tokens_list
            if not u:
                return
            input_tokens_list.append(u.prompt_token_count or 0)
            output_tokens_list.append(u.candidates_token_count or 0)
            thoughts_tokens_list.append(u.thoughts_token_count or 0)

        # Send initial request (no observation yet, just system prompt)
        contents = self._build_range_selection_contents(system_prompt)
        model_text, usage = self._call_model(contents)
        _add_usage(usage)

        # Collect initial response
        all_responses.append(model_text)

        # Parse the required one-shot range query
        action, query = self._parse_response(model_text)
        if verbose:
            print(f"\n🤖 Initial Agent Response:\n{model_text}")

        timestamps_used = []  # Track timestamps of frames that were viewed

        if action != "QUERY" or query is None:
            raise ValueError("Model did not return ACTION: QUERY <start_index> <end_index>")

        start_idx, end_idx = query
        max_scenes = MAX_SCENES_PER_QUERY
        print(f"👀 Querying range {start_idx}–{end_idx} (scene middle frames, max {max_scenes}, auto threshold)...")
        frames, scene_metadata = self.env.get_scene_middle_frames_in_range(
            start_idx,
            end_idx,
            max_scenes,
        )

        valid_frames = [(idx, ts, jpeg) for idx, ts, jpeg in frames if jpeg is not None]
        high_quality_frames = bool(scene_metadata and scene_metadata.get("high_quality_frames"))
        timestamp_details = [
            f"Index {idx} @ {format_timestamp(ts)}"
            for idx, ts, _ in valid_frames
        ]
        print(f"🕒 Timestamps given to agent ({len(timestamp_details)}): {', '.join(timestamp_details) if timestamp_details else 'none'}")

        if valid_frames:
            # Build interleaved text+image parts: label then image for each frame
            observation_parts = []
            for i, (idx, ts, jpeg) in enumerate(valid_frames):
                label = f"Frame {i+1}/{len(valid_frames)}: Index {idx}, Timestamp {format_timestamp(ts)}"
                transcript = f"Transcript: {self.env.get_transcript_at(idx)}"
                observation_parts.append(types.Part(text=label))
                observation_parts.append(types.Part(text=transcript))
                observation_parts.append(self._jpeg_part(
                    jpeg
                ))
                timestamps_used.append(ts)

            sample_description = (
                "uniformly spaced frames"
                if scene_metadata and scene_metadata.get("sampling_strategy") == "uniform_target_fallback"
                else "scene-middle frames"
            )
            header = (
                f"[RANGE OBSERVATION] {scene_metadata.get('range_bucket', 'unknown')} range query "
                f"for indices {start_idx}–{end_idx} "
                f"({scene_metadata.get('range_duration_sec', 0.0):.1f}s), "
                f"returned {len(valid_frames)} {sample_description}:"
            )
            observation_parts.insert(0, types.Part(text=header))

            print("🧠 Agent is thinking...", end="\r")
            contents = self._build_final_contents(observation_parts, question, is_na=is_na)
            media_resolution: types.MediaResolution = (
                types.MediaResolution.MEDIA_RESOLUTION_HIGH
                if high_quality_frames else types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
            )
            final_answer, usage = self._call_model(
                contents,
                media_resolution=media_resolution,
            )
            _add_usage(usage)
            all_responses.append(final_answer)

            print("\n" + "="*40)
            print("FINAL ANSWER:")
            print(final_answer)
            print(f"\nTimestamps used: {timestamps_used}")
            print(f"Frames viewed: {len(timestamps_used)}")
            print("="*40)

            token_totals = {
                "input_tokens": input_tokens_list,
                "output_tokens": output_tokens_list,
                "thoughts_tokens": thoughts_tokens_list,
            }

            return all_responses, timestamps_used, token_totals
        else:
            raise RuntimeError(f"No valid frames found in range {start_idx}–{end_idx}")


def run_evaluation(
    dataset_config: DatasetConfig,
    output_dir: Path,
    api_key: str,
    temperature: float = 0.1,
    eval_range: Optional[Tuple[int, int]] = None
):
    print("----- Scene-Aware One-Shot Evaluation -----")
    print(f"Maximum sampled frames per query: {MAX_SCENES_PER_QUERY}")

    def process_sample(sample, video_path: Path, asr_dir: Path, question: str):
        video_id   = sample["video_id"]
        sample_key = sample["key"]
        is_na      = sample.get("is_na_task", False)

        asr_path: Path = asr_dir / f"{video_id}.json" if asr_dir else None
        agent_config = {
            "api_key": api_key, "model_id": MODEL_ID,
            "video_path": video_path, "asr_path": asr_path,
            "temperature": temperature
        }

        try:
            agent = SceneAwareOneShotAgent(agent_config)
            response_list, timestamps_used, token_usage = agent.run(question, verbose=True, is_na=is_na)
            final_response = response_list[-1] if response_list else ""

            if is_na:
                predicted_num = extract_na_answer(final_response)
                gt_num = float(sample["ground_truth_text"])
                mra = compute_mra(predicted_num, gt_num) if predicted_num is not None else 0.0
                print(f"Predicted: {predicted_num}, Ground truth: {gt_num}, MRA: {mra:.3f}")
                return {
                    "key": sample_key, "video_id": video_id, "question": question,
                    "correct_answer": gt_num, "predicted_answer": predicted_num,
                    "correct": mra, "is_na_task": True,
                    "question_type": sample["question_type"] if "question_type" in sample else None,
                    "response": response_list, "timestamps_used": timestamps_used,
                    "token_usage": token_usage, "fps": agent.env.fps,
                }

            correct_answer = sample["answer_id"]
            predicted_answer = extract_answer(final_response)
            if predicted_answer == -1:
                print(f"Model gave an invalid answer: {final_response}")
            else:
                print(f"Answer: {predicted_answer}")

            correct = float(predicted_answer == correct_answer)
            print(f"Correct: {correct}")
            return {
                "key": sample_key, "video_id": video_id, "question": question,
                "correct_answer": correct_answer, "predicted_answer": predicted_answer,
                "correct": correct, "question_type": sample["question_type"] if "question_type" in sample else None,
                "response": response_list, "timestamps_used": timestamps_used,
                "token_usage": token_usage, "fps": agent.env.fps,
            }
        except Exception as e:
            print(f"Error processing {video_id}: {e}")
            import traceback
            traceback.print_exc()
            return {
                "key": sample_key, "video_id": video_id,
                "correct_answer": sample.get("answer_id", sample.get("ground_truth_text", -1)),
                "predicted_answer": -1, "correct": 0.0, "error": str(e),
            }

    run_evaluation_without_timestamps(
        dataset_config=dataset_config,
        output_dir=output_dir,
        process_sample_fn=process_sample,
        model_name=MODEL_ID,
        eval_range=eval_range,
        extra_metadata={
            "max_scenes_per_query": MAX_SCENES_PER_QUERY,
            "temperature": temperature
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minerva_folder", type=str, default=None, help="Path to Minerva dataset root folder")
    parser.add_argument("--lvbench_folder", type=str, default=None, help="Path to LVBench dataset root folder")
    parser.add_argument("--vsibench_folder", type=str, default=None, help="Path to VSIBench dataset root folder")
    parser.add_argument("--egoschema_folder", type=str, default=None, help="Path to EgoSchema dataset root folder")
    parser.add_argument("--synthetic_folder", type=str, default=None, help="Path to Synthetic dataset root folder")
    parser.add_argument("--result_dir", type=str, default=None, help="Path to directory where outputs should be stored")
    parser.add_argument("--temperature", type=float, default=0.1, help="Temperature for generation")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set.")
        sys.exit(1)

    if args.minerva_folder:
        cfg = minerva_config(Path(args.minerva_folder))
    elif args.lvbench_folder:
        cfg = lvbench_config(Path(args.lvbench_folder))
    elif args.vsibench_folder:
        cfg = vsibench_config(Path(args.vsibench_folder))
    elif args.egoschema_folder:
        cfg = egoschema_config(Path(args.egoschema_folder))
    elif args.synthetic_folder:
        cfg = synthetic_config(Path(args.synthetic_folder))
    else:
        raise ValueError("Provide --minerva_folder, --lvbench_folder, --vsibench_folder, or --egoschema_folder.")

    run_evaluation(
        dataset_config=cfg, output_dir=Path(args.result_dir) if args.result_dir else None,
        api_key=api_key, temperature=args.temperature
    )


if __name__ == "__main__":
    main()
