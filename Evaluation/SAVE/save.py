import argparse
import sys
from pathlib import Path
import io
import json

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
STOP_ON_ITERATION = None
STOP_ON_ITERATION_REPEATS = 30
# --- active_vision.py ---


class StopIterationExperimentComplete(Exception):
    """Raised after the stop-on-iteration variance experiment is saved."""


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
                "thresholds": [30.0, 25.0, 20.0, 18.0, 16.0, 14.0, 12.0, 10.0, 8.0],
                "high_quality_frames": False,
            }
        return {
            "range_bucket": "broad",
            "target_scenes": 6,
            "thresholds": [40.0, 35.0, 30.0, 25.0, 20.0, 16.0, 12.0, 10.0, 8.0, 6.0],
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
        if target_scenes is not None and len(indices) < target_scenes:
            scene_middle_indices = list(indices)
            scene_middle_set = set(scene_middle_indices)
            use_high_quality = bool(metadata["high_quality_frames"])

            uniform_sample_count = (
                int(target_scenes) - len(scene_middle_indices)
            )

            available_indices = [
                idx for idx in range(start, end + 1)
                if idx not in scene_middle_set
            ]
            uniform_sample_count = min(uniform_sample_count, len(available_indices))

            if uniform_sample_count <= 0:
                uniform_indices = []
            elif uniform_sample_count == 1:
                uniform_indices = [available_indices[len(available_indices) // 2]]
            else:
                step = (len(available_indices) - 1) / (uniform_sample_count - 1)
                uniform_indices = [
                    available_indices[round(i * step)]
                    for i in range(uniform_sample_count)
                ]

            indices = sorted(scene_middle_indices + uniform_indices)
            frames = [
                (
                    idx,
                    self.get_timestamp(idx),
                    self.get_frame_bytes(idx),
                )
                for idx in indices
            ]
            metadata["sampling_strategy"] = "uniform_target_fallback"
            metadata["detected_scene_middle_frames"] = len(scene_middle_indices)
            metadata["scene_middle_frames"] = len(scene_middle_indices)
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


class ActiveVisionAgent:
    """The Agent that reasons and acts upon the Environment."""

    def __init__(self, config: Dict):
        self.config = config
        self.client = genai.Client(
            api_key=config["api_key"],
            http_options={'api_version': 'v1alpha'}
        )
        self.env = VideoEnvironment(config["video_path"], config["asr_path"])
        self.history = []  # Text-only history of interactions

    def _compress_history(self, question: str):
        """
        Compresses the history to remove duplicate or unnecessary information.
        Makes a call to the Gemini API to summarize the findings so far.
        """
        if not self.history:
            return None, None

        print("\n🧠 Compressing history...")
        
        history_text = "\n".join(self.history)
        compression_prompt = f"""You are an expert at information compression.
Compress the interaction history below. The agent is answering: "{question}"

**Rules (follow strictly):**
1. Preserve every `[OBSERVATION: ...]` header exactly, including the query range and range policy/granularity; these are navigation anchors showing which video segments were searched.
2. For observations where the agent found NOTHING relevant: replace the body with one short phrase, e.g. "Irrelevant — <3-word reason>." No visual details.
3. For observations where the agent found SOMETHING relevant: write 1-2 terse sentences capturing only the key facts that help answer the question. Drop all descriptions irrelevant to the question. Precise frame indices are very important for future exploration, keep them if relevant.
4. End with a single "Status:" line summarising the current hypothesis and what region to search next. Leave enough context for the agent to be able to pick up where it left off previously.
5. Output ONLY the compressed result — no preamble, no meta-commentary.

**Input History:**
{history_text}

**Output:** Provide only the compressed summary. Keep it technical and factual. Each observation header must remain on its own line."""

        try:
            response = generate_with_retry(
                self.client,
                self.config["model_id"],
                [types.Part(text=compression_prompt)],
                temperature=0.0,
                thinking_budget=2048
            )
            compressed_summary = (response.text or "").strip()
            usage_compression = response.usage_metadata
            
            # Replace history with the compressed summary
            self.history = [f"[COMPRESSED HISTORY SUMMARY]:\n{compressed_summary}"]
            print(f"✅ History compressed. {self.history}")
            return usage_compression, None
        except Exception as e:
            print(f"⚠️ History compression failed: {e}. Continuing with original history.")
            return None, None

    def _construct_system_prompt(self, question: str, initial: bool = True) -> str:
        loop_format = (
            "Output exactly: **Thought**, then one **Action**. This is your first iteration, you cannot see the video, output the next action you think is reasonable."
            if initial else
            "Output exactly: **Observation**, **Thought**, then one **Action**."
        )
        observation_rule = (
            "" if initial else
            "\n**Observation:** Describe only relevant facts from the new frames, with exact frame indices."
        )

        prompt = f"""You are an Active Vision Agent.
Answer the video question using as few visual queries as needed.
Cost matters, but accuracy matters more; gather enough evidence before answering.

Video: {self.env.total_indices} frames, FPS {self.env.fps:.2f}, duration {self.env.duration:.2f}s. Frame indices are original frame numbers from 0 to {self.env.total_indices - 1}; timestamp = index / {self.env.fps:.2f}.

{loop_format}{observation_rule}
**Thought:** Explain the next most useful evidence to gather or why you can answer.
**Action:** choose exactly one:
- `ACTION: QUERY <start_index> <end_index>`: inspect that frame range and return relevant visual observations plus transcript. Example: `ACTION: QUERY 0 3000`.
A QUERY returns selected sampled frames from the requested range, not every frame. For broader queried ranges, fine details or brief events may be missed between sampled frames. If answer-changing details remain uncertain, query a narrower range.
- `ACTION: STOP`: stop only when you're certain. Do not STOP if two answers remain plausible from the visual evidence. If any answer-changing uncertainty remains, use `QUERY`.
Sometimes a precise answer might not be possible (e.g. numerical questions), in that case always provide your best estimate and stop once you're reasonably confident. Never provide an empty/invalid answer.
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
        stop_match = re.search(
            action_prefix + r"STOP(?:\*{0,2})",
            text,
            re.IGNORECASE,
        )
        if stop_match:
            action_type = "STOP"
        else:
            # Primary: QUERY <start> <end>. Ignore a legacy trailing granularity if present.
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

    def _jpeg_part(self, jpeg_bytes: bytes, media_resolution: Optional[object] = None) -> types.Part:
        """Build an image Part, optionally with per-part media resolution."""
        kwargs = {"data": jpeg_bytes, "mime_type": "image/jpeg"}
        if media_resolution is not None:
            kwargs["media_resolution"] = media_resolution
        return types.Part.from_bytes(**kwargs)

    def _build_contents(self, system_prompt: str, current_observation: Optional[List] = None) -> List:
        """
        Build the contents array for generate_content.
        Includes system prompt, scene overview, text history, and optionally the current observation with image.
        """
        contents = []
        
        # Add system prompt
        contents.append(types.Part(text=system_prompt))

        # Add text-only history (previous exchanges)
        if self.history:
            history_text = "\n\n--- SUMMARY OF PREVIOUS INTERACTIONS ---\n" + "\n\n".join(self.history) + "\n--- END OF SUMMARY ---\n"
            contents.append(types.Part(text=history_text))
        
        # Add current observation (may include image)
        if current_observation:
            contents.extend(current_observation)
        
        return contents

    def _build_final_contents(self, question: str, is_na: bool = False) -> List:
        """Build a final-answer-only request without the active-search action prompt."""
        contents = []

        if self.history:
            history_text = "\n\n".join(self.history)
            contents.append(types.Part(text=f"""Active-search transcript and observations:
{history_text}""")) 

        if is_na:
            final_prompt = f"""You are now in final-answer mode. Do not output any ACTION.

Question:
{question}

Use the transcript and observations above to answer. Output exactly one line:
Final Answer: <number>

The value after the colon must be numeric only, with no units and no trailing text. Never answer "I don't know" or "null", instead always provide your best guess."""
        else:
            final_prompt = f"""You are now in final-answer mode. Do not output any ACTION.

Question:
{question}

Use the transcript and observations above to choose one of the listed answer choices. If the evidence is incomplete, choose the most likely option. Output exactly one line:
Final Answer: (X)

X must be a single digit from the answer choices. Do not output reasoning, uncertainty, or any text after the answer."""

        contents.append(types.Part(text=final_prompt))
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

    def _usage_to_dict(self, usage: Optional[object]) -> Optional[Dict[str, int]]:
        if not usage:
            return None
        return {
            "input_tokens": usage.prompt_token_count or 0,
            "output_tokens": usage.candidates_token_count or 0,
            "thoughts_tokens": usage.thoughts_token_count or 0,
        }

    def _safe_filename_component(self, value: object) -> str:
        text = str(value) if value is not None else "unknown"
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "unknown"

    def _maybe_run_stop_iteration_experiment(
        self,
        iteration: int,
        contents: List,
        media_resolution: Optional[types.MediaResolution] = types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
    ) -> None:
        if STOP_ON_ITERATION is None or iteration != STOP_ON_ITERATION:
            return

        output_dir = self.config.get("output_dir")
        if output_dir is None:
            raise ValueError("STOP_ON_ITERATION requires --result_dir so the experiment file can be saved beside eval results.")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        sample_key = self.config.get("sample_key")
        safe_sample_key = self._safe_filename_component(sample_key)
        output_file = output_dir / f"stop_iteration_variance_{safe_sample_key}_iteration_{iteration}.json"

        print(
            f"\n--- STOP_ON_ITERATION={iteration}: rerunning this model step "
            f"{STOP_ON_ITERATION_REPEATS} times ---"
        )
        repeated_outputs = []
        for repeat_idx in range(STOP_ON_ITERATION_REPEATS):
            print(f"Variance repeat {repeat_idx + 1}/{STOP_ON_ITERATION_REPEATS}")
            try:
                model_text, usage = self._call_model(contents, media_resolution=media_resolution)
                action, query = self._parse_response(model_text)
                repeated_outputs.append({
                    "repeat_index": repeat_idx,
                    "action": action,
                    "query": {
                        "start_index": query[0],
                        "end_index": query[1],
                    } if query else None,
                    "raw_response": model_text,
                    "usage": self._usage_to_dict(usage),
                })
            except Exception as e:
                repeated_outputs.append({
                    "repeat_index": repeat_idx,
                    "action": "ERROR",
                    "query": None,
                    "raw_response": "",
                    "error": f"{type(e).__name__}: {e}",
                })

        payload = {
            "key": sample_key,
            "iteration": iteration,
            "repeats": STOP_ON_ITERATION_REPEATS,
            "model": self.config["model_id"],
            "temperature": self.config["temperature"],
            "outputs": repeated_outputs,
        }
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        print(f"Saved STOP_ON_ITERATION variance results to {output_file}")
        raise StopIterationExperimentComplete(str(output_file))

    def run(self, question: str, verbose=True, is_na: bool = False) -> Tuple[List[str], List[float], Dict]:
        """Run active vision agent and return all responses, timestamps used, and token totals.
        
        Returns:
            Tuple of (response_list, timestamps_used, token_totals)
            - response_list: List of all model responses (thoughts and actions) in chronological order
        """
        print(f"🎬 Starting Active Vision on: {self.config['video_path']}")
        print(f"❓ Question: {question}")

        # 1. Initialize with system prompt
        system_prompt = self._construct_system_prompt(question, initial=True)
        if verbose:
            print(f"\n--- 📝 SYSTEM PROMPT (Internal State) ---\n{system_prompt}\n---------------------------------------\n")

        # Reset history for this run
        self.history = []
        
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
        contents = self._build_contents(system_prompt)
        self._maybe_run_stop_iteration_experiment(0, contents)
        model_text, usage = self._call_model(contents)
        _add_usage(usage)
        
        # Collect initial response
        all_responses.append(model_text)
        # Add initial response to history
        self.history.append(f"[AGENT RESPONSE]:\n{model_text}")
        
        # Parse initial response (agent may immediately request a frame)
        action, query = self._parse_response(model_text)
        if verbose:
            print(f"\n🤖 Initial Agent Response:\n{model_text}")

        system_prompt = self._construct_system_prompt(question, initial=False)

        step_count = 0
        timestamps_used = []  # Track timestamps of frames that were viewed

        # 2. The Interaction Loop
        while step_count < self.config["max_steps"]:
            step_count += 1
            print(f"\n--- Step {step_count} ---")

            # C. Execute Action
            if action == "STOP":
                print("\n🛑 Decision: STOP signal received.")
                break

            # Compression Step: After every 5 turns
            if step_count > 0 and step_count % 5 == 0:
                usage_comp, usage_hint = self._compress_history(question)
                _add_usage(usage_comp)
                _add_usage(usage_hint)

            if action == "QUERY":
                # D. Observation Step: o_t = O(a_t, E)
                if query is None:
                    print("⚠️ Error: QUERY requested but no index found.")
                    # Add error to history and get new response
                    error_msg = "System Error: I did not find valid indices in your QUERY action."
                    self.history.append(f"[SYSTEM]: {error_msg}")
                    contents = self._build_contents(system_prompt)
                    model_text, usage = self._call_model(contents)
                    _add_usage(usage)
                    all_responses.append(model_text)
                    self.history.append(f"[AGENT RESPONSE]:\n{model_text}")
                    action, query = self._parse_response(model_text)
                    if verbose:
                        print(f"\n🤖 Agent Output:\n{model_text}")
                    continue

                start_idx, end_idx = query
                max_scenes = self.config.get("max_scenes_per_query", 10)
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
                if scene_metadata and scene_metadata.get("adaptive_threshold") is not None:
                    attempts = ", ".join(
                        f"{attempt['threshold']:.0f}->{attempt['detected_scenes']}"
                        for attempt in scene_metadata.get("threshold_attempts", [])
                    )
                    print(
                        "🎚️ Adaptive scene threshold "
                        f"selected {scene_metadata['adaptive_threshold']:.0f} "
                        f"for {scene_metadata.get('range_bucket', 'unknown')} range "
                        f"({scene_metadata.get('range_duration_sec', 0.0):.1f}s), "
                        f"target {scene_metadata['target_scenes']} scenes "
                        f"(attempts: {attempts})."
                    )
                if scene_metadata and scene_metadata.get("sampling_strategy") == "uniform_target_fallback":
                    print(
                        "📚 Target-scene uniform fallback enabled "
                        f"({scene_metadata['detected_scenes']} detected scenes, "
                        f"target {scene_metadata['target_scenes']}, "
                        f"{scene_metadata['uniform_frames']} uniform frames, "
                        f"{scene_metadata['sampled_frames']} total unique frames)."
                    )
                if high_quality_frames:
                    print(
                        "🔎 High-quality range frames enabled "
                        f"(media resolution high)."
                    )
                if scene_metadata and scene_metadata["omitted_scenes"] > 0:
                    print(
                        "⚠️ Scene sampling omitted "
                        f"{scene_metadata['omitted_scenes']} of {scene_metadata['detected_scenes']} detected scenes."
                    )

                if valid_frames:
                    # Build interleaved text+image parts: label then image for each frame
                    observation_parts = []
                    frame_labels = []
                    current_observation_indices = []
                    for i, (idx, ts, jpeg) in enumerate(valid_frames):
                        current_observation_indices.append(idx)
                        label = f"Frame {i+1}/{len(valid_frames)}: Index {idx}, Timestamp {format_timestamp(ts)}"
                        transcript = f"Transcript: {self.env.get_transcript_at(idx)}"
                        observation_parts.append(types.Part(text=label))
                        observation_parts.append(types.Part(text=transcript))
                        observation_parts.append(self._jpeg_part(
                            jpeg
                        ))
                        frame_labels.append(label)
                        timestamps_used.append(ts)

                    sample_description = (
                        "scene-middle frames supplemented with uniformly spaced frames"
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
                    if scene_metadata and scene_metadata.get("sampling_strategy") == "uniform_target_fallback":
                        uniform_notice = (
                            "\n\nUniform coverage note: these sampled frames provide coverage across the requested range, "
                            "but brief, subtle, or highly localized details can still be missed between samples. "
                            "If the answer depends on a fine distinction, query a narrower range."
                        )
                        observation_parts.append(types.Part(text=uniform_notice))
                    if scene_metadata and scene_metadata["omitted_scenes"] > 0:
                        omission_notice = (
                            "\n\nScene sampling notice: "
                            f"showing {scene_metadata['selected_scenes']} of "
                            f"{scene_metadata['detected_scenes']} detected scenes; "
                            f"{scene_metadata['omitted_scenes']} omitted. "
                            "If needed, query a narrower range."
                        )
                        observation_parts.append(types.Part(text=omission_notice))

                    print("🧠 Agent is thinking...", end="\r")
                    contents = self._build_contents(system_prompt, observation_parts)
                    media_resolution: types.MediaResolution = (
                        types.MediaResolution.MEDIA_RESOLUTION_HIGH
                        if high_quality_frames else types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
                    )
                    self._maybe_run_stop_iteration_experiment(
                        step_count,
                        contents,
                        media_resolution=media_resolution,
                    )
                    model_text, usage = self._call_model(
                        contents,
                        media_resolution=media_resolution,
                    )
                    _add_usage(usage)

                    all_responses.append(model_text)
                    history_observation = (
                        f"[OBSERVATION: Indices {start_idx}–{end_idx}, "
                        f"range_policy: {scene_metadata.get('range_bucket', 'unknown')}, "
                        f"returned_frames: {len(current_observation_indices)}]"
                    )
                    self.history.append(history_observation)
                    self.history.append(f"[AGENT RESPONSE]:\n{model_text}")
                    action, query = self._parse_response(model_text)
                else:
                    print(f"⚠️ No valid frames in range {start_idx}–{end_idx}.")
                    error_msg = f"System Error: No valid frames found in range {start_idx}–{end_idx}. Choose a different range."
                    self.history.append(f"[SYSTEM]: {error_msg}")
                    contents = self._build_contents(system_prompt)
                    model_text, usage = self._call_model(contents)
                    _add_usage(usage)
                    all_responses.append(model_text)
                    self.history.append(f"[AGENT RESPONSE]:\n{model_text}")
                    action, query = self._parse_response(model_text)
                
                if verbose:
                    print(f"\n🤖 Agent Output:\n{model_text}")
            else:
                print("⚠️ Unrecognized Action. Prompting for correction.")
                error_msg = "System Error: I did not find a valid ACTION: QUERY <start_index> <end_index> or ACTION: STOP. Please try again."
                self.history.append(f"[SYSTEM]: {error_msg}")
                contents = self._build_contents(system_prompt)
                model_text, usage = self._call_model(contents)
                _add_usage(usage)
                all_responses.append(model_text)
                self.history.append(f"[AGENT RESPONSE]:\n{model_text}")
                action, query = self._parse_response(model_text)
                if verbose:
                    print(f"\n🤖 Agent Output:\n{model_text}")

        # 3. Final Inference: y_hat = g(s_tau)
        print("\n--- 🏁 Generating Final Answer ---")
        contents = self._build_final_contents(question, is_na=is_na)
        final_answer, usage = self._call_model(contents)
        _add_usage(usage)
        
        # Collect final response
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


def run_evaluation(
    dataset_config: DatasetConfig,
    output_dir: Path,
    api_key: str,
    max_steps: int = 30,
    temperature: float = 0.1,
    eval_range: Optional[Tuple[int, int]] = None
):
    print("----- Visual Active Search Evaluation -----")
    print(f"Max steps: {max_steps} (using all original frames)")

    def process_sample(sample, video_path: Path, asr_dir: Path, question: str):
        video_id   = sample["video_id"]
        sample_key = sample["key"]
        is_na      = sample.get("is_na_task", False)

        asr_path: Path = asr_dir / f"{video_id}.json" if asr_dir else None
        agent_config = {
            "api_key": api_key, "model_id": MODEL_ID,
            "video_path": video_path, "asr_path": asr_path,
            "max_steps": max_steps, "temperature": temperature,
            "sample_key": sample_key, "output_dir": output_dir,
            "max_scenes_per_query": 40
        }

        try:
            agent = ActiveVisionAgent(agent_config)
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
        except StopIterationExperimentComplete as e:
            print(f"STOP_ON_ITERATION experiment complete: {e}")
            sys.exit(0)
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
            "max_steps": max_steps,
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
    parser.add_argument("--max_steps", type=int, default=30, help="Maximum steps for active search")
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
        api_key=api_key, max_steps=args.max_steps, temperature=args.temperature
    )


if __name__ == "__main__":
    main()
