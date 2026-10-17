import json
import re
from typing import List, Optional, Tuple, Callable, Dict, Any

from pathlib import Path
import numpy as np
from tqdm import tqdm

from .video_utils import load_transcript
from .eval_utils import (
    minerva_config,
    run_evaluation_without_timestamps
)


def find_video_file(video_dir: Path, video_mp4_dir: str, video_id: str) -> Path:
    """Find the video file with any extension."""
    exts = [".mp4", ".mkv", ".webm"]
    for ext in exts:
        # If extension is .webm, check Videos_mp4 first for a converted .mp4
        if ext == ".webm":
             mp4_converted_path = video_mp4_dir / f"{video_id}.mp4"
             if mp4_converted_path.exists():
                 return mp4_converted_path

        video_path = video_dir / f"{video_id}{ext}"
        if video_path.exists():
            return video_path
    raise FileNotFoundError(f"Video not found for {video_id}")


def create_minerva_prompt_no_timestamps(question: str, transcript: str, output_reasoning: bool):
    """Create the prompt for Gemini based on Minerva format."""

    intro = "You will be given a question about a video and five possible answer options. Watch the video carefully to answer the question."

    transcript_section = f"Transcript: {transcript}\n\n" if transcript else ""

    prompt = f"""{intro}

{transcript_section}

Question: {question}


{'''Output the final answer in the EXACT format
"Final Answer: (X)" where X is the correct
digit option choice. DO NOT OUTPUT text or any
other words with the full answer. Do not format anything in your answer. So the only output you should give is "Final Answer: (X)", NOTHING ELSE. In particular do not output your reasoning.
''' if not output_reasoning else '''After explaining your reasoning, output the
final answer in the format "Final Answer:
(X)" where X is the correct digit option choice.
Never say "unknown" or "unsure", or "None",
instead provide your most likely guess.'''}"""
    
    return prompt


def create_minerva_prompt(question: str, answer_choices: list, transcript: str,  output_reasoning: bool, timestamps: Optional[List[float]] = None, timestamps_in_prompt: bool = False) -> str:
    answer_text = "\n".join([f"({i}) {choice}" for i, choice in enumerate(answer_choices)])
    
    if timestamps and not timestamps_in_prompt:
        intro = f"You will be given a question about a video and five possible answer options. You are provided frames from the video, sampled at relevant points across the video."
    elif timestamps and timestamps_in_prompt:
        timestamps_str = ", ".join([f"{t:.1f}s" for t in timestamps])
        intro = f"You will be given a question about a video and five possible answer options. You are provided frames from the video, sampled at relevant points across the video with the following timestamps {timestamps_str}."
    else:
        intro = "You will be given a question about a video and five possible answer options. You are provided frames from the video, sampled evenly across the video."

    prompt = f"""{intro}

Transcript: {transcript}

Question: {question}

Possible answer choices:
{answer_text}

{"""Output the final answer in the EXACT format
“Final Answer: (X)” where X is the correct
digit choice. DO NOT OUTPUT text or any
other words with the full answer. Do not format anything in your answer. So the only output you should give is "Final Answer (X)", NOTHING ELSE. In particular do not output your reasoning.
""" if not output_reasoning else """After explaining your reasoning, output the
final answer in the format “Final Answer:
(X)” where X is the correct digit choice.
Never say “unknown” or “unsure”, or “None”,
instead provide your most likely guess."""}"""
    
    return prompt


def extract_answer(response: str) -> int:
    """Extract the answer digit from the model response."""
    import re

    if not response:
        return -1

    patterns = [
        r'Answer\*{0,2}:\*{0,2}\s*\*{0,2}\((\d)\)\*{0,2}',
        r'Final\s+Answer\*{0,2}:\*{0,2}\s*\*{0,2}(\d)\*{0,2}',
        r'Final\s+Answer\*{0,2}:.*?\((\d)\)',
        r'boxed\s*\{\s*(\d)\s*\}',
    ]
    for pattern in patterns:
        match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
        if match:
            return int(match.group(1))

    return -1  # Unable to extract answer


def run_minerva_evaluation_without_timestamps(
    minerva_root: Path,
    output_dir: Optional[Path],
    process_sample_fn: Callable[[Dict[str, Any], Path, Path], Dict[str, Any]],
    model_name: str,
    eval_range: Optional[Tuple[int, int]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None
) -> None:
    """Backwards-compatible wrapper — delegates to the generic eval loop."""
    run_evaluation_without_timestamps(
        dataset_config=minerva_config(minerva_root),
        output_dir=output_dir,
        process_sample_fn=process_sample_fn,
        model_name=model_name,
        eval_range=eval_range,
        extra_metadata=extra_metadata,
    )


def parse_timestamp(ts_str: str) -> float:
    """Convert timestamp string (HH:MM:SS or MM:SS) to seconds."""
    parts = list(map(int, ts_str.split(':')))
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    elif len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0.0

def extract_timestamps_from_text(text: str) -> List[float]:
    """Extract all timestamps from text and return as sorted list of seconds.
    Includes timestamps 1 second before and after each extracted timestamp for context.
    """
    # Matches H:MM:SS or MM:SS
    pattern = r'\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b'
    matches = re.finditer(pattern, text)
    timestamps = []
    for m in matches:
        full_str = m.group(0)
        ts = parse_timestamp(full_str)
        timestamps.append(ts)
        
        # timestamps.append(ts - 5.0)
        # timestamps.append(ts - 3.0)
        timestamps.append(ts - 2.0)
        timestamps.append(ts - 1.0)

        # timestamps.append(ts - 0.5)
        # timestamps.append(ts - 0.4)
        # timestamps.append(ts - 0.3)
        # timestamps.append(ts - 0.2)
        # timestamps.append(ts - 0.1)

        # timestamps.append(ts + 0.1)
        # timestamps.append(ts + 0.2)
        # timestamps.append(ts + 0.3)
        # timestamps.append(ts + 0.4)
        # timestamps.append(ts + 0.5)

        timestamps.append(ts + 1.0)
        timestamps.append(ts + 2.0)
        # timestamps.append(ts + 3.0)
        # timestamps.append(ts + 5.0)
        # timestamps.append(ts + 6.0)
        # timestamps.append(ts + 7.0)
        # timestamps.append(ts + 8.0)
        # timestamps.append(ts + 9.0)

    return sorted(list(set(timestamps)))

_LLM_TIMESTAMPS_CACHE = None

def load_llm_timestamps(timestamps_path: Path, sample_key: str) -> List[float]:
    """Load timestamps generated by LLM from a JSON file."""
    global _LLM_TIMESTAMPS_CACHE
    if not _LLM_TIMESTAMPS_CACHE and timestamps_path.exists():
        print(f"Loading LLM timestamps from {timestamps_path}")
        try:
            with open(timestamps_path, 'r', encoding='utf-8') as f:
                _LLM_TIMESTAMPS_CACHE = json.load(f)
        except Exception as e:
            print(f"Error loading timestamps file {timestamps_path}: {e}")
    elif not timestamps_path.exists():
        raise RuntimeError("Provided timestamp path doesn't exist.")

    return _LLM_TIMESTAMPS_CACHE.get(str(sample_key), [])


def get_video_duration(video_path: Path) -> float:
    """Get video duration in seconds using decord."""
    try:
        from decord import VideoReader, cpu
        vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        fps = vr.get_avg_fps()
        if fps > 0:
            return len(vr) / fps
    except Exception as e:
        print(f"Error getting duration for {video_path}: {e}")
    return 0.0


def _uniform_timestamps(duration: float, num_segments: int) -> List[float]:
    """Sample timestamps uniformly over (0, duration] using segment midpoints."""
    if num_segments <= 0:
        return []
    if duration <= 0:
        return []
    if num_segments == 1:
        return [0.0]
    seg_size = duration / num_segments
    return (seg_size / 2.0 + seg_size * np.arange(num_segments, dtype=float)).tolist()


def run_minerva_evaluation(
    inference_fn: Callable[[Path, str, List[float]], str], 
    output_dir: Optional[Path],
    minerva_root: Path,
    output_reasoning: bool = True,
    use_reasoning_timestamps: bool = False,
    reasoning_timestamps_in_prompt: bool = False,
    uniform_num_segments: int = 32,
    eval_range: Optional[Tuple[int, int]] = None,
    timestamps: Optional[List[float]] = None,
    include_transcript: bool = True
):
    """
    Run evaluation on Minerva dataset.
    
    Args:
        inference_fn: Function that takes (video_path, prompt_text, timestamps) and returns response string.
        output_dir: Directory to save results (None to skip saving).
        dataset_path: Path to minerva.json.
        output_reasoning: If True the model is prompted to output its reasoning along with the final answer.
        use_reasoning_timestamps: If True, extract timestamps from reasoning field for sampling.
        minerva_root: Root directory containing Minerva dataset structure. 
                      If provided, updates VIDEO_DIR, VIDEO_MP4_DIR, ASR_DIR and default dataset_path.
        reasoning_timestamps_in_prompt: If True the reasoning timestamps are provided in the prompt to the model.
        uniform_num_segments: Number of uniformly sampled timestamps when use_reasoning_timestamps is False.
        timestamps: Optional list of timestamps to use for all videos.
        include_transcript: If True, include transcript in the prompt. If False, only provide frames.
    """
    dataset_path = minerva_root / "minerva.json"

    video_dir = minerva_root / "Videos"
    video_mp4_dir = minerva_root / "Videos_mp4"
    asr_dir = video_dir / "asr_json"

    timestamp_dir = minerva_root / "extracted_timestamps.json"
        

    print(f"Loading Minerva dataset from {dataset_path}")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        minerva_data = json.load(f)
        
    print(f"Total samples: {len(minerva_data)}")
    print(f"Sampling strategy: {'Reasoning Timestamps' if use_reasoning_timestamps else 'Uniform'}")
    
    results = []
    correct_count = 0
    total_count = 0
    results_file = None
    
    # Load existing results if resuming from checkpoint (only if output_dir is provided)
    processed_keys = set()
    results_to_rerun_indices = []

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        results_file = output_dir / "minerva_evaluation_results.json"

    if results_file and results_file.exists():
        print(f"Found existing results file, loading checkpoint...")
        try:
            with open(results_file, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
            results = existing_data.get('results', [])
            
            print(f"Analyzing {len(results)} existing entries...")
            
            for i, r in enumerate(results):
                is_video_missing = (str(r.get('response')) == 'VIDEO_NOT_FOUND')
                has_error_field = ('error' in r)

                if not has_error_field and "CUDA out of memory" not in str(r.get('response')):
                    # Valid Answer
                    total_count += 1
                    if r.get('correct'):
                        correct_count += 1
                    processed_keys.add(r['key'])
                
                elif is_video_missing:
                    # Permanent skipping error, count as processed
                    processed_keys.add(r['key'])
                
                else:
                    # Transient error, mark for rerun
                    results_to_rerun_indices.append(i)

            print(f"Checkpoint status: {len(processed_keys)} valid/permanent-error samples. {len(results_to_rerun_indices)} marked for re-run.")

        except Exception as e:
            print(f"Error loading checkpoint, starting fresh: {e}")
            results = []
            correct_count = 0
            total_count = 0
            processed_keys = set()
            results_to_rerun_indices = []
    elif not results_file:
        print("No output directory specified - results will not be saved")

    def save_results():
        if output_dir is None or results_file is None:
            return  # Skip saving if no output directory specified
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                "total_samples": len(minerva_data),
                "evaluated_samples": total_count,
                "correct": correct_count,
                "accuracy": (correct_count / total_count * 100) if total_count > 0 else 0.0,
                "results": results
            }, f, indent=2, ensure_ascii=False)
    
    eval_range = eval_range if eval_range else (0, len(minerva_data))
    start, stop = eval_range

    # Map key -> sample for quick access during re-runs
    key_to_sample = {s['key']: s for s in minerva_data}

    # --- PHASE 1: Rerun invalid entries in-place ---
    if results_to_rerun_indices:
        print(f"\n--- Re-running {len(results_to_rerun_indices)} invalid entries found in checkpoint ---")
        for idx in tqdm(results_to_rerun_indices, desc="Retrying errors"):
            old_result = results[idx]
            key = old_result['key']
            
            if key not in key_to_sample:
                continue
            
            sample = key_to_sample[key]
            video_id = sample["video_id"]
            question = sample["question"]
            answer_choices = [
                sample["answer_choice_0"], sample["answer_choice_1"], 
                sample["answer_choice_2"], sample["answer_choice_3"], 
                sample["answer_choice_4"]
            ]
            correct_answer = sample["answer_id"]

            try:
                video_path = find_video_file(video_dir, video_mp4_dir, video_id)
            except FileNotFoundError as e:
                print(f"Skipping {video_id}: {e}")
                results[idx] = {
                    "key": key, "video_id": video_id, "correct_answer": correct_answer,
                    "predicted_answer": -1, "correct": False, "response": "VIDEO_NOT_FOUND", "error": str(e)
                }
                save_results()
                continue
            
            # Timestamp extraction for Phase 1
            current_timestamps = timestamps
            if not current_timestamps:
                if use_reasoning_timestamps and timestamp_dir.exists():
                    current_timestamps = load_llm_timestamps(timestamp_dir, sample["key"])
                elif use_reasoning_timestamps and "reasoning" in sample:
                    current_timestamps = extract_timestamps_from_text(sample["reasoning"])
                
                if not current_timestamps:
                    duration = get_video_duration(video_path)
                    current_timestamps = _uniform_timestamps(duration, uniform_num_segments)

            transcript = load_transcript(asr_dir, video_id, current_timestamps) if include_transcript else ""
            prompt_text = create_minerva_prompt(question, answer_choices, transcript, output_reasoning, current_timestamps, reasoning_timestamps_in_prompt)

            try:
                response = inference_fn(video_path, prompt_text, current_timestamps)
                predicted_answer = extract_answer(response)
                correct = (predicted_answer == correct_answer)

                total_count += 1
                if correct: correct_count += 1
                
                results[idx] = {
                    "key": key,
                    "video_id": video_id,
                    "question": question,
                    "correct_answer": correct_answer,
                    "predicted_answer": predicted_answer,
                    "correct": correct,
                    "response": response,
                    "timestamps": current_timestamps,
                    "include_transcript": include_transcript,
                }
                
                processed_keys.add(key)
                save_results()
                print(f"Successfully repaired {key} (Correct: {correct})")

            except Exception as e:
                print(f"Retry failed for {video_id}: {e}")
                results[idx]['error'] = str(e)
                save_results()

    # --- PHASE 2: Standard Loop ---
    for sample in tqdm(minerva_data[start:stop], desc="Evaluating"):
        video_id = sample["video_id"]
        sample_key = sample["key"]
        
        # Skip already processed samples
        if sample_key in processed_keys:
            continue
        
        question = sample["question"]
        answer_choices = [
            sample["answer_choice_0"],
            sample["answer_choice_1"],
            sample["answer_choice_2"],
            sample["answer_choice_3"],
            sample["answer_choice_4"]
        ]
        correct_answer = sample["answer_id"]
        
        # Find video file
        try:
            video_path = find_video_file(video_dir, video_mp4_dir, video_id)
        except FileNotFoundError as e:
            print(f"Skipping {video_id}: {e}")
            result = {
                "key": sample["key"],
                "video_id": video_id,
                "correct_answer": correct_answer,
                "predicted_answer": -1,
                "correct": False,
                "response": "VIDEO_NOT_FOUND",
                "error": str(e)
            }
            results.append(result)
            if len(results) % 10 == 0:
                save_results()
            continue

        # Extract timestamps (reasoning-based or uniform)
        current_timestamps = timestamps
        
        if not current_timestamps:
            if use_reasoning_timestamps and timestamp_dir.exists():
                current_timestamps = load_llm_timestamps(timestamp_dir, sample["key"])
                if not current_timestamps:
                    print(f"No timestamps found for {video_id}")
                    current_timestamps = None
            elif use_reasoning_timestamps and "reasoning" in sample:
                current_timestamps = extract_timestamps_from_text(sample["reasoning"])
                if not current_timestamps:
                    print(f"No timestamps found for {video_id}")
                    current_timestamps = None
            
            if not current_timestamps:
                duration = get_video_duration(video_path)
                current_timestamps = _uniform_timestamps(duration, uniform_num_segments)

        # Load transcript
        transcript = load_transcript(asr_dir, video_id, current_timestamps) if include_transcript else ""

        print(f"Timestamps: {current_timestamps}\n")
        # Create prompt
        prompt_text = create_minerva_prompt(question, answer_choices, transcript, output_reasoning, current_timestamps, reasoning_timestamps_in_prompt)

        # Run inference
        try:
            response = inference_fn(video_path, prompt_text, current_timestamps)

            print(response)

            # Extract predicted answer
            predicted_answer = extract_answer(response)
            
            if predicted_answer == -1:
                print(f"Model gave an invalid answer: {response}")
            else:
                print(f"Answer: {predicted_answer}")

            correct = (predicted_answer == correct_answer)

            print(f"Correct: {correct}")
            
            result = {
                "key": sample["key"],
                "video_id": video_id,
                "question": question,
                "correct_answer": correct_answer,
                "predicted_answer": predicted_answer,
                "correct": correct,
                "response": response,
                "timestamps": current_timestamps,
                "include_transcript": include_transcript,
            }
            
            results.append(result)
            
            total_count += 1
            if correct:
                    correct_count += 1
                
            if len(results) % 10 == 0:
                save_results()

            if total_count % 10 == 0 and total_count > 0:
                print(f"Current Accuracy: {correct_count / total_count}")
            
        except Exception as e:
            print(f"Error processing {video_id}: {e}")
            result = {
                "key": sample["key"],
                "video_id": video_id,
                "correct_answer": correct_answer,
                "predicted_answer": -1,
                "correct": False,
                "response": "",
                "error": str(e)
            }
            results.append(result)
            if len(results) % 10 == 0:
                save_results()

    # Final stats
    if total_count > 0:
        accuracy = correct_count / total_count * 100
        print(f"\n{'='*50}")
        print(f"Final Results:")
        print(f"Total evaluated: {total_count}")
        print(f"Correct: {correct_count}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"{'='*50}")
    else:
        accuracy = 0.0

    # Save results
    save_results()
    
    if output_dir is not None:
        print(f"\nResults saved to {results_file}")
    else:
        print(f"\nEvaluation complete (results not saved)")
