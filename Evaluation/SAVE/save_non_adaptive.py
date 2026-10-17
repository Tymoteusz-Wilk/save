import argparse
import sys
from pathlib import Path
import json

import re
import os
from typing import List, Dict, Tuple, Optional
from google import genai
from google.genai import types

from ..minerva_eval_utils import extract_answer
from ..eval_utils import DatasetConfig, minerva_config, lvbench_config, vsibench_config, egoschema_config, run_evaluation_without_timestamps, VideoEnvironment
from ..vsibench_utils import extract_na_answer, compute_mra
from ..video_utils import format_timestamp
from ..gemini_utils import generate_with_retry

# --- Configuration ---
MODEL_ID = "gemini-3-flash-preview"
STOP_ON_ITERATION = None
STOP_ON_ITERATION_REPEATS = 30
HIGH_QUALITY_FRAMES = 10
# --- active_vision.py ---


class StopIterationExperimentComplete(Exception):
    """Raised after the stop-on-iteration variance experiment is saved."""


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
1. Preserve every `[OBSERVATION: Indices ...]` header exactly — these are navigation anchors showing which video segments were searched.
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
            compressed_summary = response.text.strip()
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
            "Output exactly: **Thought**, then one **Action**."
            if initial else
            "Output exactly: **Observation**, **Thought**, then one **Action**."
        )
        observation_rule = (
            "" if initial else
            "\n**Observation:** Describe only relevant facts from the new frames, with exact frame indices."
        )

        prompt = f"""You are an Active Vision Agent.
Answer the video question using as few visual queries as needed. You initially cannot see the video.
Cost matters, but accuracy matters more; gather enough evidence before answering.

Video: {self.env.total_indices} frames, FPS {self.env.fps:.2f}, duration {self.env.duration:.2f}s. Frame indices are original frame numbers from 0 to {self.env.total_indices - 1}; timestamp = index / {self.env.fps:.2f}.

{loop_format}{observation_rule}
**Thought:** Explain the next most useful evidence to gather or why you can answer.
**Action:** choose exactly one:
- `ACTION: QUERY <start_index> <end_index> <granularity>`: scene-segment a range and return selected scene-middle frames plus transcript. Granularity is `high`, `medium`, or `low`; broad ranges are sampled down to {self.config.get("max_scenes_per_query", 10)} scenes. Beware that you might miss crucial details when using lower granularities. Example: `ACTION: QUERY 0 3000 low`.
- `ACTION: STOP`: stop only when you're certain. Do not STOP if two answers remain plausible from the visual evidence. If any answer-changing uncertainty remains, use `QUERY`.
Sometimes a precise answer might not be possible (e.g. numerical questions), in that case try to refine your estimate and stop once you're reasonably confident.
Question: "{question}"
Do not hallucinate.
"""
        return prompt

    def _parse_response(
        self,
        text: str,
    ) -> Tuple[str, Optional[Tuple[int, int, str]]]:
        """Parses the LLM output for Action."""
        action_type = "UNKNOWN"
        target = None
        valid_granularities = {"high", "medium", "low"}

        action_prefix = r"(?:\*{0,2})ACTION:?(?:\*{0,2})\s*:?\s*(?:\*{0,2})"
        stop_match = re.search(
            action_prefix + r"STOP(?:\*{0,2})",
            text,
            re.IGNORECASE,
        )
        if stop_match:
            action_type = "STOP"
        else:
            # Primary: QUERY <start> <end> <granularity>
            match = re.search(
                action_prefix + r"QUERY\s+(\d+)\s+(\d+)(?:\s+([A-Za-z]+))?(?:\*{0,2})",
                text,
                re.IGNORECASE,
            )
            if match:
                granularity = (match.group(3) or "medium").lower()
                if granularity in valid_granularities:
                    action_type = "QUERY"
                    target = (int(match.group(1)), int(match.group(2)), granularity)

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
        media_resolution: str = "MEDIA_RESOLUTION_MEDIUM"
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

        return response.text.strip(), response.usage_metadata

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
                        "granularity": query[2],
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

            # Compression Step: After every 5 turns
            if step_count > 0 and step_count % 5 == 0:
                usage_comp, usage_hint = self._compress_history(question)
                _add_usage(usage_comp)
                _add_usage(usage_hint)

            # C. Execute Action
            if action == "STOP":
                print("\n🛑 Decision: STOP signal received.")
                break

            elif action == "QUERY":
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

                start_idx, end_idx, granularity = query
                max_scenes = self.config.get("max_scenes_per_query", 10)
                print(f"👀 Querying range {start_idx}–{end_idx} (scene middle frames, max {max_scenes}, granularity {granularity})...")
                frames, scene_metadata = self.env.get_scene_middle_frames_in_range(
                    start_idx,
                    end_idx,
                    max_scenes,
                    granularity
                )

                high_quality = len(frames) <= HIGH_QUALITY_FRAMES and granularity == "high" 

                valid_frames = [(idx, ts, jpeg) for idx, ts, jpeg in frames if jpeg is not None]
                timestamp_details = [
                    f"Index {idx} @ {format_timestamp(ts)}"
                    for idx, ts, _ in valid_frames
                ]
                print(f"🕒 Timestamps given to agent: {', '.join(timestamp_details) if timestamp_details else 'none'}")

                if scene_metadata and scene_metadata["omitted_scenes"] > 0:
                    print(
                        "⚠️ Scene sampling omitted "
                        f"{scene_metadata['omitted_scenes']} of {scene_metadata['detected_scenes']} detected scenes."
                    )

                if high_quality:
                    print(f"Giving {len(valid_frames)} high-quality frames to the model.")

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

                    sample_description = "scene-middle frames sampled"

                    header = (
                        f"[RANGE OBSERVATION] Queried indices {start_idx}–{end_idx} with "
                        f"{granularity} granularity, {len(valid_frames)} {sample_description}:"
                    )
                    observation_parts.insert(0, types.Part(text=header))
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

                    self._maybe_run_stop_iteration_experiment(
                        step_count,
                        contents                    )
                    model_text, usage = self._call_model(
                        contents,
                        media_resolution="MEDIA_RESOLUTION_HIGH" if high_quality else "MEDIA_RESOLUTION_MEDIUM"
                    )
                    _add_usage(usage)

                    all_responses.append(model_text)
                    history_observation = (
                        f"[OBSERVATION: Indices {start_idx}–{end_idx}, granularity: {granularity}, "
                        f"returned_frames: {len(current_observation_indices)}, "
                        f"frame_indices: {', '.join(str(idx) for idx in current_observation_indices)}]"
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
                error_msg = "System Error: I did not find a valid ACTION: QUERY <start_index> <end_index> <granularity> or ACTION: STOP. Granularity must be high, medium, or low. Please try again."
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
            "max_scenes_per_query": 40,
            "high_quality_max_frames": 4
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
                    "question_type": sample["question_type"],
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
                "correct": correct, "question_type": sample["question_type"],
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
            "temperature": temperature,
            "high_quality_max_frames": 4
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minerva_folder", type=str, default=None, help="Path to Minerva dataset root folder")
    parser.add_argument("--lvbench_folder", type=str, default=None, help="Path to LVBench dataset root folder")
    parser.add_argument("--vsibench_folder", type=str, default=None, help="Path to VSIBench dataset root folder")
    parser.add_argument("--egoschema_folder", type=str, default=None, help="Path to EgoSchema dataset root folder")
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
    else:
        raise ValueError("Provide --minerva_folder, --lvbench_folder, --vsibench_folder, or --egoschema_folder.")

    run_evaluation(
        dataset_config=cfg, output_dir=Path(args.result_dir) if args.result_dir else None,
        api_key=api_key, max_steps=args.max_steps, temperature=args.temperature
    )


if __name__ == "__main__":
    main()
