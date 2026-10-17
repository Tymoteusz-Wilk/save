import argparse
import sys
from pathlib import Path
import json
import io

import re
import os
from typing import List, Dict, Tuple, Optional
from PIL import Image
from google import genai
from google.genai import types
from decord import VideoReader, cpu

from ..minerva_eval_utils import extract_answer
from ..eval_utils import DatasetConfig, minerva_config, lvbench_config, vsibench_config, egoschema_config, run_evaluation_without_timestamps
from ..vsibench_utils import extract_na_answer, compute_mra
from ..video_utils import format_timestamp
from ..gemini_utils import generate_with_retry

# --- Configuration ---
MODEL_ID = "gemini-3-flash-preview"

# --- active_vision.py ---

class VideoEnvironment:
    """Handles video file interaction (The 'Environment' E)."""

    def __init__(self, path: str, asr_path: str):
        self.path = path
        self.asr_path = asr_path
        self._validate_and_extract_info()

    def _validate_and_extract_info(self):
        """Validate video and extract basic info (fps, total_frames)."""
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Video file not found: {self.path}")
        try:
            vr = VideoReader(self.path, ctx=cpu(0))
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
            vr = VideoReader(self.path, ctx=cpu(0))
            frame_array = vr[frame_idx].asnumpy()  # RGB format
            
            # Convert to PIL Image (handles RGB natively)
            frame = Image.fromarray(frame_array).convert("RGB")
            
            # Encode to JPEG
            buffer = io.BytesIO()
            frame.save(buffer, format='JPEG', quality=85, optimize=True)
            return buffer.getvalue()
        except Exception as e:
            print(f"Error reading frame {frame_idx}: {e}")
            return None
    
    def get_transcript_at(self, frame_idx: int) -> Optional[str]:
        """Get transcript text near the given frame index."""
        if not self.asr_path or not os.path.exists(self.asr_path):
            return None

        timestamp = frame_idx / self.fps

        with open(self.asr_path, 'r', encoding='utf-8') as f:
            asr_data = json.load(f)
        
        segments = asr_data.get("segments", [])


        for seg in segments:
            start = seg['start']
            end = seg['end']
            text = seg['text']

            if start - 5 <= timestamp <= end + 5:
                return f"[{start:5.1f}–{end:5.1f}] {text}"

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
1. Preserve every `[OBSERVATION at ...]` header exactly, including the query range and range policy/granularity; these are navigation anchors showing which video segments were searched.
2. For observations where the agent found NOTHING relevant: replace the body with one short phrase, e.g. "Irrelevant — <3-word reason>." No visual details.
3. For observations where the agent found SOMETHING relevant: write 1-2 terse sentences capturing only the key facts that help answer the question. Drop all descriptions irrelevant to the question. Precise frame indices are very important for future exploration, keep them if relevant.
4. End with a single "Status:" line summarising the current hypothesis and what region to search next. Leave enough context for the agent to be able to pick up where it left off previously.
5. Output ONLY the compressed result — no preamble, no meta-commentary.

**Input History:**
{history_text}

**Output:** Provide only the compressed summary. Keep it technical and factual. Each observation header must remain on its own line """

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

    def _construct_system_prompt(self, question: str) -> str:
        """
        Constructs the initial system state (s_0).
        Embeds the POMDP formulation: Observation cost vs Information Gain.
        """

        prompt = f"""You are an Active Vision Agent.
**Role:** You are an intelligent video analyst tasked with answering a user question.
**Constraints:**
1. You CANNOT see the video initially. You are "blind" but have a list of available timestamps.
2. Observing frames is an "expensive" action. You MUST minimize the number of queries and only request frames that are strictly necessary to answer the question or refine your search. Use as few frames as possible.
3. Beware of skipping over large chunks of the video, you might miss crucial information.

**Interface:**
You have access to the full original video with {self.env.total_indices} frames (no downsampling applied).
The video has an FPS (frames per second) of {self.env.fps:.2f}, and the total duration is approximately {self.env.duration:.2f} seconds.
Frame indices range from 0 to {self.env.total_indices - 1}, where index 0 is the first frame and index {self.env.total_indices - 1} is the last frame.
Each frame index directly corresponds to the actual frame number in the video.
To convert a frame index to timestamp: timestamp = index / {self.env.fps:.2f}

**Protocol (The Loop):**
At each step, you must output a "Thought" followed by exactly one action "Action".

1. **Thought:** Analyze previous observations. Formulate a hypothesis. Decide what frame would give the most information (information gain) or whether more information is necessary.
2. **Action:**
   - To see a single frame: `ACTION: QUERY <Index>`
   - To answer the question (if confident): `ACTION: STOP`

**Goal:** Answer the question: "{question}"
Remember one action only, so if you do `ACTION: ...`, no more output after that.
Do not hallucinate. If you need to see the middle, query the middle index. If you need to see the end, query the last index. Please output the first thoughts + action you'd like to take.
"""
        return prompt

    def _parse_response(self, text: str) -> Tuple[str, Optional[int]]:
        """Parses the LLM output for Thought and Action."""
        text = text.upper()

        action_type = "UNKNOWN"
        target_idx = None

        # Extract Action — allow bolding and small separator variations
        stop_match = re.search(r"(?:\*{0,2})ACTION:?(?:\*{0,2})\s*:?\s*STOP", text)
        if stop_match:
            action_type = "STOP"
        else:
            # Allow optional markdown bolding around ACTION (e.g. **ACTION**: QUERY 3)
            match = re.search(r"(?:\*{0,2})ACTION:?(?:\*{0,2})\s*:?\s*QUERY\s*(\d+)", text)
            if match:
                action_type = "QUERY"
                target_idx = int(match.group(1))

        print(f"In parse_response: {action_type}, {target_idx}")

        return action_type, target_idx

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

    def _call_model(self, contents: List) -> Tuple[str, Optional[object]]:
        """
        Call the model with generate_content and return (text, usage_metadata).
        """
        response = generate_with_retry(
            self.client,
            self.config["model_id"],
            contents,
            temperature=self.config["temperature"],
            thinking_budget=2048
        )
        return response.text.strip(), response.usage_metadata

    def run(self, question: str, verbose=True, is_na: bool = False) -> Tuple[List[str], List[float], Dict]:
        """Run active vision agent and return all responses, timestamps used, and token totals.
        
        Returns:
            Tuple of (response_list, timestamps_used, token_totals)
            - response_list: List of all model responses (thoughts and actions) in chronological order
        """
        print(f"🎬 Starting Active Vision on: {self.config['video_path']}")
        print(f"❓ Question: {question}")

        # 1. Initialize with system prompt
        system_prompt = self._construct_system_prompt(question)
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
        model_text, usage = self._call_model(contents)
        _add_usage(usage)
        
        # Collect initial response
        all_responses.append(model_text)
        # Add initial response to history
        self.history.append(f"[AGENT RESPONSE]:\n{model_text}")
        
        # Parse initial response (agent may immediately request a frame)
        action, idx = self._parse_response(model_text)
        if verbose:
            print(f"\n🤖 Initial Agent Response:\n{model_text}")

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
                if idx is None:
                    print("⚠️ Error: Query requested but no index found.")
                    # Add error to history and get new response
                    error_msg = "System Error: I did not find a valid index in your QUERY action."
                    self.history.append(f"[SYSTEM]: {error_msg}")
                    contents = self._build_contents(system_prompt)
                    model_text, usage = self._call_model(contents)
                    _add_usage(usage)
                    all_responses.append(model_text)
                    self.history.append(f"[AGENT RESPONSE]:\n{model_text}")
                    action, idx = self._parse_response(model_text)
                    if verbose:
                        print(f"\n🤖 Agent Output:\n{model_text}")
                    continue

                ts = self.env.get_timestamp(idx) if idx < self.env.total_frames else 0.0
                print(f"👀 Observing Index {idx} ({ts:.2f}s)...")
                jpeg_bytes = self.env.get_frame_bytes(idx)

                if jpeg_bytes:
                    # Create the current observation with image
                    frame_part = types.Part(
                        inline_data=types.Blob(
                            mime_type="image/jpeg",
                            data=jpeg_bytes
                        ),
                    )
                    # Get transcript at this index
                    transcript = self.env.get_transcript_at(idx)
                    observation_text = f"[CURRENT OBSERVATION] Image at Index {idx}, Timestamp {format_timestamp(ts)}."
                    if transcript:
                        observation_text += f"\nTranscript: {transcript}"
                    observation_text += "\n\nPlease:\n1. Extract and describe ONLY the aspects of this frame that are relevant to answering the question. Be selective and concise - this description will be stored in your context history for future iterations, so only include information that helps answer the question.\n2. Do NOT duplicate information you've already mentioned in previous observations - only add new relevant details.\n3. Continue with your next Thought and Action."
                    text_part = types.Part(text=observation_text)

                    # Build contents with system prompt, history, and current observation (with image)
                    print("🧠 Agent is thinking...", end="\r")
                    contents = self._build_contents(system_prompt, [text_part, frame_part])
                    model_text, usage = self._call_model(contents)
                    _add_usage(usage)
                    
                    # Track timestamp of viewed frame
                    timestamps_used.append(ts)
                    
                    # Collect response
                    all_responses.append(model_text)
                    # Add observation (text only) and response to history
                    history_observation = f"[OBSERVATION at Index {idx}, Timestamp {format_timestamp(ts)}]"
                    self.history.append(history_observation)
                    self.history.append(f"[AGENT RESPONSE]:\n{model_text}")
                else:
                    print(f"⚠️ Invalid Index {idx}. Penalizing agent.")
                    error_msg = f"System Error: Index {idx} is out of bounds."
                    self.history.append(f"[SYSTEM]: {error_msg}")
                    contents = self._build_contents(system_prompt)
                    model_text, usage = self._call_model(contents)
                    _add_usage(usage)
                    all_responses.append(model_text)
                    self.history.append(f"[AGENT RESPONSE]:\n{model_text}")
                
                if verbose:
                    print(f"\n🤖 Agent Output:\n{model_text}")
                
                # Parse next action
                action, idx = self._parse_response(model_text)

            else:
                print("⚠️ Unrecognized Action. Prompting for correction.")
                error_msg = "System Error: I did not find a valid ACTION: QUERY <idx> or ACTION: STOP. Please try again."
                self.history.append(f"[SYSTEM]: {error_msg}")
                contents = self._build_contents(system_prompt)
                model_text, usage = self._call_model(contents)
                _add_usage(usage)
                all_responses.append(model_text)
                self.history.append(f"[AGENT RESPONSE]:\n{model_text}")
                action, idx = self._parse_response(model_text)
                if verbose:
                    print(f"\n🤖 Agent Output:\n{model_text}")

        # 3. Final Inference: y_hat = g(s_tau)
        print("\n--- 🏁 Generating Final Answer ---")
        if is_na:
            final_prompt = """You have stopped active search. After explaining your reasoning, output the
final answer in the format “Final Answer: <number>” where <number> is your numeric answer.
Do not include units or any other text after the number. Never output "unknown", "unsure" or "none", instead provide your most likely guess. DO NOT output any new action."""
        else:
            final_prompt = """You have stopped active search. After explaining your reasoning, output the
final answer in the format “Final Answer:
(X)” where X is the correct digit choice.
Never say “unknown” or “unsure”, or “None”,
instead provide your most likely guess. DO NOT output any new action."""
        
        self.history.append(f"[SYSTEM]: {final_prompt}")
        contents = self._build_contents(system_prompt)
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
    temperature: float = 0.5,
    eval_range: Optional[Tuple[int, int]] = None,
):
    print("----- Visual Active Search Evaluation -----")
    print(f"Max steps: {max_steps} (using all original frames)")

    def process_sample(sample, video_path: Path, asr_dir: Path, question: str):
        video_id   = sample["video_id"]
        sample_key = sample["key"]
        is_na      = sample.get("is_na_task", False)

        asr_path = str(asr_dir / f"{video_id}.json") if asr_dir else None
        agent_config = {
            "api_key": api_key, "model_id": MODEL_ID,
            "video_path": str(video_path), "asr_path": asr_path,
            "max_steps": max_steps, "temperature": temperature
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
        extra_metadata={"max_steps": max_steps, "temperature": temperature, "jpeg_quality": 85},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minerva_folder", type=str, default=None, help="Path to Minerva dataset root folder")
    parser.add_argument("--lvbench_folder", type=str, default=None, help="Path to LVBench dataset root folder")
    parser.add_argument("--vsibench_folder", type=str, default=None, help="Path to VSIBench dataset root folder")
    parser.add_argument("--egoschema_folder", type=str, default=None, help="Path to EgoSchema dataset root folder")
    parser.add_argument("--result_dir", type=str, required=True, help="Path to directory where outputs should be stored")
    parser.add_argument("--max_steps", type=int, default=30, help="Maximum steps for active search")
    parser.add_argument("--temperature", type=float, default=0.5, help="Temperature for generation")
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
        dataset_config=cfg, output_dir=Path(args.result_dir),
        api_key=api_key, max_steps=args.max_steps, temperature=args.temperature,
    )


if __name__ == "__main__":
    main()