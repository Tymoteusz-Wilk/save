from pathlib import Path
import os
import sys
import argparse
import subprocess
from typing import Optional, Tuple, Dict
import json
import time

from google import genai
from google.genai import types

from ..minerva_eval_utils import create_minerva_prompt_no_timestamps, extract_answer
from ..eval_utils import minerva_config, synthetic_config, DatasetConfig, run_evaluation_without_timestamps
from ..gemini_utils import generate_with_retry

THINKING_BUDGET = 2048
TOKENS_PER_FRAME = 70 # From Gemini public docs
MIN_VIDEO_FPS = 0.05
MAX_VIDEO_FRAMES = 3600

MAX_VIDEO_FPS = 24

MODEL_ID = "gemini-3-flash-preview"

api_key = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)


def get_video_duration_seconds(video_path: Path) -> float:
    """Read a video's container duration without decoding it."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    duration_seconds = float(result.stdout.strip())
    if duration_seconds <= 0:
        raise ValueError(f"Invalid video duration for {video_path}: {duration_seconds}")
    return duration_seconds


def get_num_input_tokens_by_sample_save(save_evaluation: Path):
    with open(save_evaluation, "r") as f:
        save_eval = json.load(f)

    save_results = save_eval["results"]

    input_tokens_by_key = {}
    for sample in save_results:
        if "token_usage" not in sample:
            continue
        key = sample["key"]
        total_input_tokens = sum(sample["token_usage"]["input_tokens"])

        input_tokens_by_key[key] = total_input_tokens

    return input_tokens_by_key


def upload_and_wait(video_path: Path) -> genai.types.File:
    """Upload video file and wait for it to become ACTIVE."""
    print(video_path)
    print(f"Uploading {video_path.name}...")
    uploaded_file = client.files.upload(file=str(video_path))

    # Wait for the file to become ACTIVE
    while uploaded_file.state.name == "PROCESSING":
        time.sleep(5)
        uploaded_file = client.files.get(name=uploaded_file.name)

    if uploaded_file.state.name != "ACTIVE":
        raise RuntimeError(f"File processing failed with state {uploaded_file.state.name}")

    return uploaded_file


def delete_uploaded_files(uploaded_files_cache: dict):
    """Delete all uploaded files from Gemini storage to free quota."""
    for video_id, uploaded_file in list(uploaded_files_cache.items()):
        try:
            client.files.delete(name=uploaded_file.name)
            print(f"Deleted uploaded file for {video_id}")
        except Exception as e:
            print(f"Warning: could not delete file for {video_id}: {e}")
    uploaded_files_cache.clear()


def delete_all_uploaded_files():
    """Delete every uploaded file currently present in Gemini storage."""
    deleted_count = 0
    try:
        for uploaded_file in client.files.list():
            try:
                client.files.delete(name=uploaded_file.name)
                print(f"Deleted existing uploaded file {uploaded_file.name}")
                deleted_count += 1
            except Exception as e:
                print(f"Warning: could not delete existing file {uploaded_file.name}: {e}")
    except Exception as e:
        print(f"Warning: could not list existing uploaded files: {e}")
        return

    print(f"Startup cleanup removed {deleted_count} uploaded files.")


def run_evaluation(
    dataset_config: DatasetConfig,
    output_dir: Path,
    save_eval_json: Path,
    output_reasoning: bool = True,
    eval_range: Optional[Tuple[int, int]] = None,
): 
    delete_all_uploaded_files()
    uploaded_files_cache = {}
    video_duration_cache = {}


    def process_sample(sample: Dict, video_path: Path, asr_dir: Path, question: str):
        save_input_tokens_by_key = get_num_input_tokens_by_sample_save(save_eval_json)

        video_id = sample["video_id"]
        sample_key = sample["key"]
        correct_answer = sample["answer_id"]

        try:
            if video_id in uploaded_files_cache:
                uploaded_file = uploaded_files_cache[video_id]
            else:
                uploaded_file = upload_and_wait(video_path)
                uploaded_files_cache[video_id] = uploaded_file
        except Exception as e:
            print(f"Error uploading video {video_id}: {e}")
            return {
                "key": sample_key, "video_id": video_id, "correct_answer": correct_answer,
                "predicted_answer": -1, "correct": 0.0, "response": "UPLOAD_FAILED", "error": str(e),
            }

        if video_id not in video_duration_cache:
            video_duration_cache[video_id] = get_video_duration_seconds(video_path)
        duration_seconds = video_duration_cache[video_id]

        prompt_text = create_minerva_prompt_no_timestamps(question, "", output_reasoning)
        text_input_tokens = client.models.count_tokens(
            model=MODEL_ID,
            contents=types.Content(parts=[types.Part(text=prompt_text)]),
        ).total_tokens

        video_part_05fps = types.Part(
            file_data=types.FileData(
                file_uri=uploaded_file.uri,
                mime_type=uploaded_file.mime_type,
            ),
            video_metadata=types.VideoMetadata(fps=0.5)
        )

        video_part_10fps = types.Part(
            file_data=types.FileData(
                file_uri=uploaded_file.uri,
                mime_type=uploaded_file.mime_type,
            ),
            video_metadata=types.VideoMetadata(fps=1.0)
        )
        
        video_tokens_05fps = client.models.count_tokens(
            model=MODEL_ID,
            contents=types.Content(parts=[video_part_05fps]),
        ).total_tokens

        video_tokens_10fps = client.models.count_tokens(
            model=MODEL_ID,
            contents=types.Content(parts=[video_part_10fps]),
        ).total_tokens

        visual_slope = (video_tokens_10fps - video_tokens_05fps) * 2
        fixed_overhead = video_tokens_10fps - visual_slope
        visual_budget = (save_input_tokens_by_key[sample_key] - text_input_tokens)

        requested_fps = (visual_budget - fixed_overhead) / visual_slope
        fps = max(MIN_VIDEO_FPS, requested_fps)
        frame_limited_fps = MAX_VIDEO_FRAMES / duration_seconds
        if fps > frame_limited_fps:
            print(
                f"Capping FPS from {fps:.4f} to {frame_limited_fps:.4f} "
                f"to stay within {MAX_VIDEO_FRAMES} sampled frames."
            )
            fps = frame_limited_fps
        fps = min(fps, MAX_VIDEO_FPS)
        if requested_fps < MIN_VIDEO_FPS:
            print(
                f"Target budget is below the prompt/audio minimum; "
                f"using minimum FPS {MIN_VIDEO_FPS} instead of {requested_fps:.4f}."
            )

        video_part = types.Part(
            file_data=types.FileData(
                file_uri=uploaded_file.uri,
                mime_type=uploaded_file.mime_type,
            ),
            video_metadata=types.VideoMetadata(fps=fps)
        )

        print(fps)

        response = generate_with_retry(client, MODEL_ID, contents=[video_part, types.Part(text=prompt_text)], thinking_budget=THINKING_BUDGET)
        usage = response.usage_metadata


        token_usage = {
            "input_tokens": (usage.prompt_token_count or 0),
            "output_tokens": (usage.candidates_token_count or 0),
            "thoughts_tokens": (usage.thoughts_token_count or 0),
        }

        predicted_answer = extract_answer(response.text)
        if predicted_answer == -1:
            raise ValueError(f"Model gave an invalid answer: {response.text}")

        correct = float(predicted_answer == correct_answer)
        print(f"Correct: {correct}")
        
        return {
            "key": sample_key, "video_id": video_id, "question": question,
            "correct_answer": correct_answer, "predicted_answer": predicted_answer,
            "correct": correct, "is_na_task": False, "question_type": sample["question_type"] if "question_type" in sample else None,
            "response": response.text, "token_usage": token_usage,
        }

    try:
        run_evaluation_without_timestamps(
            dataset_config=dataset_config,
            output_dir=output_dir,
            process_sample_fn=process_sample,
            model_name=MODEL_ID,
            eval_range=eval_range,
        )
    finally:
        delete_uploaded_files(uploaded_files_cache)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minerva_folder", type=str, default=None, help="Path to Minerva dataset root folder")
    parser.add_argument("--synthetic_folder", type=str, default=None, help="Path to Synthetic dataset root folder")
    parser.add_argument("--save_eval", type=str, default=None, help="SAVE evaluation JSON")
    parser.add_argument("--result_dir", type=str, required=True, help="Path to directory where outputs should be stored")
    args = parser.parse_args()

    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set.")
        sys.exit(1)

    if args.minerva_folder:
        cfg = minerva_config(Path(args.minerva_folder))
    elif args.synthetic_folder:
        cfg = synthetic_config(Path(args.synthetic_folder))
    else:
        raise ValueError("Provide --minerva_folder or --synthetic_folder.")

    save_eval_file = Path(args.save_eval)

    run_evaluation(cfg, Path(args.result_dir), save_eval_json=save_eval_file, output_reasoning=False)


if __name__ == "__main__":
    main()
