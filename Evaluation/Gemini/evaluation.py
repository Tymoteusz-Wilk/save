import os
import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple, Dict

from google import genai
from google.genai import types

from ..minerva_eval_utils import (
        extract_answer,
        create_minerva_prompt_no_timestamps,
    )
from ..eval_utils import DatasetConfig, minerva_config, lvbench_config, vsibench_config, egoschema_config, run_evaluation_without_timestamps
from ..vsibench_utils import extract_na_answer, compute_mra, create_vsibench_na_prompt, create_vsibench_mca_prompt


# Configure API
api_key = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

MODEL_ID = "gemini-3-flash-preview"
RETRY_INTERVAL_SECONDS = 10
VIDEO_FPS = 1.0
THINKING_BUDGET = 2048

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


def gemini_inference(uploaded_file, prompt_text: str) -> Tuple[str, dict]:
    """Run inference with Gemini using the uploaded video file.

    Returns:
        Tuple of (response_text, token_totals_dict)
    """
    video_part = types.Part(
        file_data=types.FileData(
            file_uri=uploaded_file.uri,
            mime_type=uploaded_file.mime_type,
        ),
        video_metadata=types.VideoMetadata(fps=VIDEO_FPS),
    )
    max_retries = 4
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=types.Content(parts=[video_part, types.Part(text=prompt_text)]),
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                    thinking_config=types.ThinkingConfig(
                        include_thoughts=True,
                        thinking_budget=THINKING_BUDGET
                    )
                )
            )
            # Extract token usage
            usage = response.usage_metadata
            token_totals = {
                "input_tokens": (usage.prompt_token_count or 0),
                "output_tokens": (usage.candidates_token_count or 0),
                "thoughts_tokens": (usage.thoughts_token_count or 0),
            }
            return response.text, token_totals
        except Exception as e:
            error_str = str(e).lower()
            if "429" in error_str or "quota" in error_str or "resource exhausted" in error_str or "unavailable" in error_str:
                if attempt < max_retries - 1:
                    wait_time = RETRY_INTERVAL_SECONDS * (attempt + 1)
                    print(f"Rate limit hit. Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
            raise e

    # If we get here, all retries failed
    return "ERROR: Max retries exceeded", {"input_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0}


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
    output_reasoning: bool = True,
    eval_range: Optional[Tuple[int, int]] = None,
):
    delete_all_uploaded_files()
    uploaded_files_cache = {}

    def process_sample(sample: Dict, video_path: Path, _asr_dir: Path, question: str):
        video_id = sample["video_id"]
        sample_key = sample["key"]
        is_na = sample.get("is_na_task", False)
        correct_answer = sample.get("ground_truth_text") if is_na else sample["answer_id"]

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

        if is_na:
            prompt_text = create_vsibench_na_prompt(question, output_reasoning)
        elif sample.get("dataset_source"):
            # VSIBench MCA
            prompt_text = create_vsibench_mca_prompt(question, output_reasoning)
        else:
            prompt_text = create_minerva_prompt_no_timestamps(question, "", output_reasoning)

        try:
            response, token_usage = gemini_inference(uploaded_file, prompt_text)
            print(f"\n{response}")

            if is_na:
                predicted_num = extract_na_answer(response)
                gt_num = float(sample["ground_truth_text"])
                mra = compute_mra(predicted_num, gt_num) if predicted_num is not None else 0.0
                print(f"Predicted: {predicted_num}, GT: {gt_num}, MRA: {mra:.3f}")
                return {
                    "key": sample_key, "video_id": video_id, "question": question,
                    "correct_answer": gt_num, "predicted_answer": predicted_num,
                    "correct": mra, "is_na_task": True, "question_type": sample["question_type"],
                    "response": response, "token_usage": token_usage,
                }

            predicted_answer = extract_answer(response)
            if predicted_answer == -1:
                print(f"Model gave an invalid answer: {response}")
            else:
                print(f"Answer: {predicted_answer}")

            correct = float(predicted_answer == correct_answer)
            print(f"Correct: {correct}")

            return {
                "key": sample_key, "video_id": video_id, "question": question,
                "correct_answer": correct_answer, "predicted_answer": predicted_answer,
                "correct": correct, "is_na_task": False, "question_type": sample["question_type"],
                "response": response, "token_usage": token_usage,
            }
        except Exception as e:
            print(f"Error processing {video_id}: {e}")
            return {
                "key": sample_key, "video_id": video_id, "correct_answer": correct_answer,
                "predicted_answer": -1, "correct": 0.0, "error": str(e),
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
    parser.add_argument("--lvbench_folder", type=str, default=None, help="Path to LVBench dataset root folder")
    parser.add_argument("--vsibench_folder", type=str, default=None, help="Path to VSIBench dataset root folder")
    parser.add_argument("--egoschema_folder", type=str, default=None, help="Path to EgoSchema dataset root folder")
    parser.add_argument("--result_dir", type=str, required=True, help="Path to directory where outputs should be stored")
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

    run_evaluation(output_dir=Path(args.result_dir), dataset_config=cfg)


if __name__ == "__main__":
    main()
