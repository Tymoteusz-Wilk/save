import os
import argparse
import sys
import json
import ast
import re
import random
import gc

from typing import Optional, Tuple, List, Dict
from pathlib import Path

from PIL import Image
from decord import VideoReader, cpu

import numpy as np

from google import genai
from google.genai import types

from ..minerva_eval_utils import extract_answer, create_minerva_prompt_no_timestamps
from ..eval_utils import DatasetConfig, minerva_config, lvbench_config, vsibench_config, egoschema_config, run_evaluation_without_timestamps
from ..vsibench_utils import extract_na_answer, compute_mra
from ..video_utils import format_timestamp, load_transcript
from ..gemini_utils import pil_to_jpeg_part, generate_with_retry, send_with_retry
from .clip_utils import frame_retrieval_seg

MODEL_ID = "gemini-3-flash-preview"

# Mode constants
MODE_MULTIMODAL = "multimodal"
MODE_CAPTION = "caption"

# Evaluation constants
STEP1_SAMPLES = 5
MAX_ITERATIONS = 4

# Configure API
api_key = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)


def parse_json(text):
    if not text:
        return None
    text = text.strip()

    def _loads(candidate):
        candidate = candidate.strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

        try:
            parsed = ast.literal_eval(candidate)
            if isinstance(parsed, (dict, list)):
                return parsed
        except Exception:
            pass

        try:
            repaired = re.sub(r"'(\w+)'(\s*):", r'"\1"\2:', candidate)
            repaired = re.sub(r": '(.+?)'(\s*)([,}])", r': "\1"\2\3', repaired)
            return json.loads(repaired)
        except Exception:
            return None

    # Remove markdown code blocks (e.g., ```json ... ```), tolerating
    # extra text on the opening fence line.
    if text.startswith("```"):
        text = re.sub(r"^```[^\n]*\n?", "", text).strip()
        text = re.sub(r"\n?```\s*$", "", text).strip()

    parsed = _loads(text)
    if parsed is not None:
        return parsed

    # If the model adds prose/log text around the JSON, recover the first
    # balanced object or array and parse that.
    for opener, closer in (("{", "}"), ("[", "]")):
        for match in re.finditer(re.escape(opener), text):
            start = match.start()
            depth = 0
            in_string = False
            escape = False
            for i, char in enumerate(text[start:]):
                if in_string:
                    if escape:
                        escape = False
                    elif char == "\\":
                        escape = True
                    elif char == '"':
                        in_string = False
                    continue

                if char == '"':
                    in_string = True
                elif char == opener:
                    depth += 1
                elif char == closer:
                    depth -= 1
                    if depth == 0:
                        parsed = _loads(text[start:start + i + 1])
                        if parsed is not None:
                            return parsed
                        break

    return None

def parse_text_find_confidence(text):
    item = parse_json(text)
    try:
        raw_confidence = item["confidence"]
        if isinstance(raw_confidence, str):
            normalized = raw_confidence.strip().lower()
            label_to_score = {
                "insufficient information": 1,
                "partial information": 2,
                "sufficient information": 3,
            }
            if normalized in label_to_score:
                return label_to_score[normalized]
            match_obj = re.search(r"[1-3]", normalized)
            if match_obj:
                return int(match_obj.group(0))

        match = int(raw_confidence)
        if match in range(1, 4):
            return match
        else:
            return random.randint(1, 3)
    except Exception as e:
        print(f"Confidence Parsing Error: {e}", file=sys.stderr)
        return 1


def caption_frame(frame: Image.Image, query: str, target_description: Optional[str] = None) -> str:
    """Generate a caption for a single frame using Gemini, conditioned on a query."""
    condition = f"Question to answer: {query}"
    if target_description:
        condition += f"\nSpecific visual content to look for: {target_description}"

    prompt = f"""You are an expert video analyst. Describe this video frame in detail, specifically focusing on information relevant to the following context:
{condition}

In your description, focus on:
- Main subjects/objects visible
- Actions or activities occurring
- Scene/environment description
- Any text visible
- Relevant spatial relationships

Provide a concise but comprehensive description in 2-3 sentences."""
    
    contents = [prompt, pil_to_jpeg_part(frame, max_width=None)]
    resp = generate_with_retry(client, MODEL_ID, contents)
    return resp.text or "", resp.usage_metadata


def caption_frames(frames: List[Tuple[Image.Image, float]], indices: List[int], query: str, 
                   index_to_description: Optional[Dict[int, str]] = None,
                   caption_cache: Optional[Dict[int, str]] = None) -> tuple[dict, list]:
    """Caption multiple frames and return a dictionary mapping frame info to captions.
    Uses caption_cache to avoid re-captioning.
    """
    labels_to_captions = {}
    index_to_description = index_to_description or {}
    
    # caption_cache is updated in-place
    if caption_cache is None:
        caption_cache = {}

    total_usage = []
    for (frame, timestamp), idx in zip(frames, indices):
        if idx not in caption_cache:
            target_description = index_to_description.get(idx)
            caption, token_usage = caption_frame(frame, query, target_description=target_description)
            caption_cache[idx] = caption
            total_usage.append(token_usage)
        
        labels_to_captions[
            f"Frame at {format_timestamp(timestamp)} (index {idx})"
        ] = caption_cache[idx]
    return labels_to_captions, total_usage


def create_caption_prompt(question: str, captions: dict, transcript: str, output_reasoning: bool, is_na: bool = False) -> str:
    """Create a text-only prompt using frame captions instead of actual frames.
    """
    captions_text = "\n".join([f"{key}: {value}" for key, value in captions.items()])

    if is_na:
        intro = "You will be given a question about a video. You are provided descriptions of frames sampled from the video at relevant points."
        if output_reasoning:
            format_instruction = 'After explaining your reasoning, output your final answer as a number in the format "Final Answer: <number>" (e.g., "Final Answer: 42.5"). Never say "unknown" or "unsure", instead provide your most likely guess.'
        else:
            format_instruction = 'Output your final answer as a number in the format "Final Answer: <number>" (e.g., "Final Answer: 42.5"). DO NOT output any other text.'
    else:
        intro = "You will be given a question about a video and some possible answer options. You are provided descriptions of frames sampled from the video at relevant points."
        if output_reasoning:
            format_instruction = 'After explaining your reasoning, output the\nfinal answer in the format "Final Answer:\n(X)" where X is the correct digit choice.\nNever say "unknown" or "unsure", or "None",\ninstead provide your most likely guess.'
        else:
            format_instruction = 'Output the final answer in the EXACT format\n"Final Answer: (X)" where X is the correct\ndigit choice. DO NOT OUTPUT text or any\nother words with the full answer. Do not format anything in your answer. So the only output you should give is "Final Answer: (X)", NOTHING ELSE. In particular do not output your reasoning.'

    prompt = f"""{intro}

Frame Descriptions:
{captions_text}

Transcript: {transcript}

Question: {question}

{format_instruction}"""

    return prompt


def self_eval(chat, answer: str):
    confidence_format = {"confidence": "xxx"}
    
    prompt = f"""
Please assess the confidence level in your decision-making process for the answer you just provided:
"{answer}"

Criteria for Evaluation:
Insufficient Information (Confidence Level: 1): If information is too lacking for a reasonable conclusion.
Partial Information (Confidence Level: 2): If information partially supports an informed guess.
Sufficient Information (Confidence Level: 3): If information fully supports a well-informed decision.

Assessment Focus:
Evaluate based on the relevance, completeness, and clarity of the provided information in relation to the decision-making context.
Return only valid JSON in the format {confidence_format}. The confidence value must be the integer 1, 2, or 3, not a label or explanation.
"""
    response = send_with_retry(chat, prompt)
    return response.text, response.usage_metadata


def generate_new_segments(chat, segment_des):
    """Generate new segment descriptions using the existing chat session."""
    formatted_description = {
        "frame_descriptions": [
            {"segment_id": 1, "duration": "xxx - xxx", "description": "frame of xxx"},
            {"segment_id": 2, "duration": "xxx - xxx", "description": "frame of xxx"},
            {"segment_id": 3, "duration": "xxx - xxx", "description": "frame of xxx"},
        ]
    }
    
    prompt = f"""
    So the information in our previous frames was not sufficient.
    
    Objective:
    Our goal is to identify additional frames that contain crucial information necessary for answering the question. These frames should not only address the query directly but should also complement the insights from the previous frames.
    
    To achieve this, we will:
    1. Divide the video into candidate segments based on the intervals between the initial frames. 
    Candidate Segments (ID: Start-End in Indices): {segment_des}
    
    2. Determine which segments are likely to contain frames that are most relevant to the question. These frames should capture key visual elements (objects, humans, interactions, actions, scenes) that help answer the question.
    
    Instructions:
    - For each frame identified as potentially relevant, provide a concise description focusing on essential visual elements.
    - Use a single sentence per frame.
    - If the specifics of a segment's visual content are uncertain based on the current information, use placeholders for specific actions or objects, but ensure the description still conveys the segment's relevance to the query.
    - You may select multiple frames from one segment if necessary.
    
    Return the descriptions and the segment_id in JSON format.
    - "segment_id" must be an integer from the Candidate Segments keys (1 to {len(segment_des)}).
    - "duration" must match the duration string from the chosen candidate segment.
    
    Example Output:
    ```json
    {json.dumps(formatted_description)}
    ```
    Output just the JSON object, nothing else.
    """
    
    response = send_with_retry(chat, prompt)
    return response.text, response.usage_metadata


def retrieve_segment_frames(parsed_segments: dict, sample_idx: List[int], video_path: Path, cache_dir: Path = None) -> List[int]:
    """Use CLIP to find the best-matching frame per description in parsed_segments."""
    descriptions = parsed_segments.get("frame_descriptions", [])
    if not descriptions:
        print("No frame descriptions found in parsed segments.")
        return []
    return frame_retrieval_seg(descriptions, sample_idx, video_path, cache_dir=cache_dir)


def load_video_frames(video_path: Path, indices: List[int], fps: Optional[float] = None) -> List[Tuple[Image.Image, float]]:
    """Extract frames from video using a short-lived Decord reader."""
    indices = sorted(list(set(indices)))
    if not indices:
        return []

    vr = None
    frames = []
    try:
        vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        if fps is None:
            fps = float(vr.get_avg_fps())

        raw_frames = vr.get_batch(indices).asnumpy()
        for offset, idx in enumerate(indices):
            frame = Image.fromarray(raw_frames[offset]).convert("RGB")
            frames.append((frame, idx / fps))
        del raw_frames
    finally:
        if vr is not None:
            del vr
        gc.collect()

    return frames


def answer_question(question: str, video_id: str, asr_dir: Path, video_path: Path, output_reasoning: bool, is_na: bool = False, clip_cache_dir: Path = None, step1_samples: int = 5, max_iterations: int = 2, mode: str = MODE_MULTIMODAL):
    """Answer a video question using either multimodal or caption-based approach.

    `question` is pre-formatted by eval_utils and includes answer choices (MCA) or
    numerical-answer prefix (NA).
    """
    metadata_reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
    try:
        num_frames = len(metadata_reader)
        fps = float(metadata_reader.get_avg_fps())
    finally:
        del metadata_reader
        gc.collect()

    # Step 1: Uniform sampling
    sample_idx = sorted(set(np.linspace(0, num_frames-1, num=step1_samples, dtype=int).tolist()))
    sample_timestamps = [float(i) / fps for i in sample_idx]

    print(f"Timestamps: {sample_timestamps}")

    transcript = load_transcript(asr_dir, video_id, sample_timestamps) if asr_dir else "[No transcript available]"
    frames = load_video_frames(video_path, sample_idx, fps=fps)

    # Clip retrieval helpers
    index_to_description = {}
    caption_cache = {}

    chat_config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(
            thinking_budget=2048
        ),
        media_resolution=types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
        max_output_tokens=4096,
        temperature=0.0
    )

    # Initialize Chat
    chat = client.chats.create(model=MODEL_ID,
                               config=chat_config)

    # Token counters (safe-access). We'll sum these across all chat responses.
    total_input_tokens = 0
    total_output_tokens = 0
    total_thoughts_tokens = 0

    def _add_usage(u):
        nonlocal total_input_tokens, total_output_tokens, total_thoughts_tokens
        if not u:
            return
        total_input_tokens += (u.prompt_token_count or 0)
        total_output_tokens += (u.candidates_token_count or 0)
        total_thoughts_tokens += (u.thoughts_token_count or 0)

    def _extract(text: str):
        return extract_na_answer(text) if is_na else extract_answer(text)

    # Prepare Initial Prompt
    if mode == MODE_CAPTION:
        print("Captioning frames...")
        captions, total_usage = caption_frames(frames, sample_idx, question, index_to_description, caption_cache)
        prompt = create_caption_prompt(question, captions, transcript, output_reasoning=output_reasoning, is_na=is_na)
        contents = [prompt]

        for usage_metadata in total_usage:
            _add_usage(usage_metadata)
    else:
        if is_na:
            if output_reasoning:
                na_fmt = 'After explaining your reasoning, output your final answer as a number in the format "Final Answer: <number>" (e.g., "Final Answer: 42.5"). Never say "unknown" or "unsure", instead provide your most likely guess.'
            else:
                na_fmt = 'Output your final answer as a number in the format "Final Answer: <number>" (e.g., "Final Answer: 42.5"). DO NOT output any other text.'
            transcript_section = f"Transcript: {transcript}\n\n" if transcript else ""
            prompt = f"You will be given a question about a video. You are provided frames from the video, sampled at relevant points across the video.\n\n{transcript_section}Question: {question}\n\n{na_fmt}"
        else:
            prompt = create_minerva_prompt_no_timestamps(question, transcript, output_reasoning=output_reasoning)
        contents = [prompt]
        for (frame, timestamp), index in zip(frames, sample_idx):
            contents.append(f"[FRAME t={format_timestamp(timestamp)}, index={index}]")
            contents.append(pil_to_jpeg_part(frame, max_width=None))

    # -- Step 1 Inference ---
    response = send_with_retry(chat, contents)
    _add_usage(response.usage_metadata)

    initial_text = response.text
    predicted_answer = _extract(initial_text)

    # --- Self-Eval ---
    confidence_str, eval_usage = self_eval(chat, initial_text)
    _add_usage(eval_usage)
    confidence = parse_text_find_confidence(confidence_str)

    responses = [initial_text]
    confidence_scores = [confidence]
    timestamps_used = [sample_timestamps]

    print(f"Confidence: {confidence}")
    
    # --- Refinement Loop ---
    iterations = 0
    while confidence < 3 and iterations < max_iterations:
        print(f"Not confident enough, iteration {iterations}")

        sample_idx_sorted = sorted(sample_idx)
        segment_des = {
            i + 1: f"{sample_idx_sorted[i]}-{sample_idx_sorted[i + 1]}"
            for i in range(len(sample_idx_sorted) - 1)
        }

        # Ask chat to identify segments
        new_segments, segments_usage = generate_new_segments(chat, segment_des)
        _add_usage(segments_usage)
        parsed_segments = parse_json(new_segments)

        print(new_segments)
        print(parsed_segments)

        if parsed_segments:
            # CLIP Retrieval
            new_frame_indices = retrieve_segment_frames(parsed_segments, sample_idx_sorted, video_path, cache_dir=clip_cache_dir)
            
            # Update descriptions map
            descriptions = parsed_segments.get("frame_descriptions", [])
            for idx, desc_obj in zip(new_frame_indices, descriptions):
                index_to_description[idx] = desc_obj.get("description")

            # Match the sorted, unique order used by load_video_frames.
            existing_set = set(sample_idx)
            new_indices = sorted({idx for idx in new_frame_indices if idx not in existing_set})
            
            if not new_indices:
                print("No new frames found. Stopping.")
                break

            # Update master list for next iteration's segment logic
            sample_idx.extend(new_indices)
            
            new_frames = load_video_frames(video_path, new_indices, fps=fps)
            new_timestamps_list = [float(idx)/fps for idx in new_indices]
            print(f"New Timestamps: {new_timestamps_list}")

            # Prepare update message
            update_contents = ["Here are additional frames retrieved based on your request:"]
            
            if mode == MODE_CAPTION:
                print("Captioning new frames...")
                new_captions, total_usage = caption_frames(new_frames, new_indices, question, index_to_description, caption_cache)
                captions_text = "\n".join([f"{key}: {value}" for key, value in new_captions.items()])
                update_contents.append(f"\nNew Frame Descriptions:\n{captions_text}")

                for usage_metadata in total_usage:
                    _add_usage(usage_metadata)
            else:
                for (frame, timestamp), idx in zip(new_frames, new_indices):
                    update_contents.append(f"[FRAME t={format_timestamp(timestamp)}, index={idx}]")
                    update_contents.append(pil_to_jpeg_part(frame, max_width=None))
            
            update_contents.append("\nPlease re-evaluate your answer to the original question given this new information. Output the Final Answer again.")

            # Send Update
            try:
                response = send_with_retry(chat, update_contents)
                _add_usage(response.usage_metadata)
            except Exception as e:
                print(f"GenAI Error during refinement: {e}")
                break

            response_text = response.text
            predicted_answer = _extract(response_text)

            # Re-Eval Confidence
            confidence_str, eval_usage = self_eval(chat, response_text)
            _add_usage(eval_usage)
            confidence = parse_text_find_confidence(confidence_str)

            iterations += 1
            responses.append(response_text)
            confidence_scores.append(confidence)
            timestamps_used.append(new_timestamps_list)
        else:
            raise RuntimeError("No Parsed Segments Available")
    
    token_totals = {
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "thoughts_tokens": total_thoughts_tokens,
    }
    
    return responses, confidence_scores, timestamps_used, predicted_answer, token_totals



def run_evaluation(
    dataset_config: DatasetConfig,
    output_dir: Path,
    output_reasoning: bool = True,
    eval_range: Optional[Tuple[int, int]] = None,
    step1_samples: int = 5,
    max_iterations: int = 2,
    mode: str = MODE_MULTIMODAL,
):
    print(f"Mode: {mode}")
    print("----- VideoAgent Evaluation -----")
    clip_cache_dir = dataset_config.video_dir.parent / "clip_cache"

    def process_sample(sample, video_path, asr_dir, question: str):
        video_id   = sample["video_id"]
        sample_key = sample["key"]
        is_na      = sample.get("is_na_task", False)

        try:
            responses, confidence_scores, timestamps_used, predicted_answer, token_usage = answer_question(
                question, video_id, asr_dir, video_path,
                output_reasoning=output_reasoning, is_na=is_na,
                clip_cache_dir=clip_cache_dir,
                step1_samples=step1_samples, max_iterations=max_iterations, mode=mode
            )

            if is_na:
                gt_num = float(sample["ground_truth_text"])
                mra = compute_mra(predicted_answer, gt_num) if predicted_answer is not None else 0.0
                return {
                    "key": sample_key, "video_id": video_id, "question": question,
                    "correct_answer": gt_num, "predicted_answer": predicted_answer,
                    "correct": mra, "is_na_task": True,
                    "question_type": sample["question_type"],
                    "response": responses, "mode": mode, "token_usage": token_usage,
                }

            correct_answer = sample["answer_id"]
            correct = float(predicted_answer == correct_answer)
            return {
                "key": sample_key, "video_id": video_id, "question": question,
                "correct_answer": correct_answer, "predicted_answer": predicted_answer,
                "correct": correct, "question_type": sample["question_type"],
                "response": responses, "confidence_scores": confidence_scores,
                "timestamps_used": timestamps_used, "mode": mode, "token_usage": token_usage,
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
        extra_metadata={"mode": mode, "step1_samples": step1_samples, "max_iterations": max_iterations},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minerva_folder", type=str, default=None, help="Path to Minerva dataset root folder")
    parser.add_argument("--lvbench_folder", type=str, default=None, help="Path to LVBench dataset root folder")
    parser.add_argument("--vsibench_folder", type=str, default=None, help="Path to VSIBench dataset root folder")
    parser.add_argument("--egoschema_folder", type=str, default=None, help="Path to EgoSchema dataset root folder")
    parser.add_argument("--result_dir", type=str, required=True, help="Path to directory where outputs should be stored")
    parser.add_argument("--mode", type=str, choices=[MODE_MULTIMODAL, MODE_CAPTION], default=MODE_CAPTION,
                        help=f"Reasoning mode: '{MODE_MULTIMODAL}' uses actual video frames, '{MODE_CAPTION}' captions frames first then reasons with text only")
    args = parser.parse_args()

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
        dataset_config=cfg,
        output_dir=Path(args.result_dir),
        output_reasoning=True,
        step1_samples=STEP1_SAMPLES,
        max_iterations=MAX_ITERATIONS,
        mode=args.mode,
    )
