import argparse
import os
from pathlib import Path
from typing import Optional, Tuple

from . import config
from ..eval_utils import DatasetConfig, minerva_config, lvbench_config, vsibench_config, egoschema_config, run_evaluation_without_timestamps
from ..minerva_eval_utils import extract_answer
from ..vsibench_utils import extract_na_answer, compute_mra
from .frame_caption import process_video
from .dvd_core import DVDCoreAgent


def _process_sample(sample, video_path: Path, asr_dir: Path, dataset_root: Path, question: str):
    video_id   = sample["video_id"]
    sample_key = sample["key"]
    is_na      = sample.get("is_na_task", False)

    output_caption_folder = dataset_root / "DeepVideoDiscovery" / video_id / "Captions"
    video_db_path = dataset_root / "DeepVideoDiscovery" / video_id / "database.json"

    if not is_na:
        correct_answer = sample["answer_id"]

    caption_file = os.path.join(output_caption_folder, "captions.json")
    token_usage_preprocess = None

    if not os.path.exists(caption_file):
        print("Processing video to get captions...")
        token_usage_preprocess = process_video(video_path, output_caption_folder, asr_dir)
        print("Captions generated.")
    else:
        print(f"Captions already exist at {caption_file}.")

    print("Initializing DVDCoreAgent...")
    agent = DVDCoreAgent(video_db_path, caption_file, video_path, config.MAX_ITERATIONS)
    print("Agent initialized.")

    print(f"Running agent with question: '{question}'")
    responses, token_usage_agent, tool_call_msgs = agent.run(question=question)

    if is_na:
        predicted_num = extract_na_answer(responses[-1])
        gt_num = float(sample["ground_truth_text"])
        mra = compute_mra(predicted_num, gt_num)
        return {
            "key": sample_key, "video_id": video_id, "question": question,
            "correct_answer": gt_num, "predicted_answer": predicted_num,
            "correct": mra, "is_na_task": True,
            "question_type": sample.get("question_type", ""),
            "response": responses,
            "token_usage": {"preprocessing": token_usage_preprocess, "agent": token_usage_agent},
            "tool_call_msgs": tool_call_msgs,
        }

    predicted_answer = extract_answer(responses[-1])
    if predicted_answer == -1:
        print(f"Model gave an invalid answer: {responses[-1]}")
    else:
        print(f"Answer: {predicted_answer}")

    correct = float(predicted_answer == correct_answer)
    return {
        "key": sample_key, "video_id": video_id, "question": question,
        "correct_answer": correct_answer, "predicted_answer": predicted_answer,
        "correct": correct, "question_type": sample.get("question_type", ""),
        "response": responses,
        "token_usage": {"preprocessing": token_usage_preprocess, "agent": token_usage_agent},
        "tool_call_msgs": tool_call_msgs,
    }


def run_evaluation(
    dataset_config: DatasetConfig,
    output_dir: Path,
    eval_range: Optional[Tuple[int, int]] = None,
):
    dataset_root = dataset_config.dataset_json.parent

    run_evaluation_without_timestamps(
        dataset_config=dataset_config,
        output_dir=output_dir,
        process_sample_fn=lambda s, vp, asr, q: _process_sample(s, vp, asr, dataset_root, q),
        model_name=config.GEMINI_VLM_MODEL_NAME,
        eval_range=eval_range,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minerva_folder", type=str, default=None, help="Path to Minerva dataset root folder")
    parser.add_argument("--lvbench_folder", type=str, default=None, help="Path to LVBench dataset root folder")
    parser.add_argument("--vsibench_folder", type=str, default=None, help="Path to VSIBench dataset root folder")
    parser.add_argument("--egoschema_folder", type=str, default=None, help="Path to EgoSchema dataset root folder")
    parser.add_argument("--result_dir", type=str, required=True, help="Path to directory where outputs should be stored")
    args = parser.parse_args()

    if args.minerva_folder:
        run_evaluation(minerva_config(Path(args.minerva_folder)), Path(args.result_dir))
    elif args.lvbench_folder:
        run_evaluation(lvbench_config(Path(args.lvbench_folder)), Path(args.result_dir))
    elif args.vsibench_folder:
        run_evaluation(vsibench_config(Path(args.vsibench_folder)), Path(args.result_dir))
    elif args.egoschema_folder:
        run_evaluation(egoschema_config(Path(args.egoschema_folder)), Path(args.result_dir))
    else:
        raise ValueError("Provide --minerva_folder, --lvbench_folder, --vsibench_folder, or --egoschema_folder.")


if __name__ == "__main__":
    main()
