import argparse
from pathlib import Path
from typing import Optional, Tuple

from . import config
from .vca_core import VCAAgent
from ..eval_utils import DatasetConfig, minerva_config, lvbench_config, vsibench_config, egoschema_config, run_evaluation_without_timestamps
from ..vsibench_utils import compute_mra


def _process_sample(sample, video_path: Path, asr_dir: Path, question: str):
    video_id   = sample["video_id"]
    sample_key = sample["key"]
    is_na      = sample.get("is_na_task", False)

    agent = VCAAgent(video_path, asr_dir)
    result = agent.run(question=question)

    predicted_answer = result["final_response"]

    if is_na:
        gt_num = float(sample["ground_truth_text"])
        mra = compute_mra(predicted_answer, gt_num) if predicted_answer is not None else 0.0
        return {
            "key": sample_key, "video_id": video_id, "question": question,
            "correct_answer": gt_num, "predicted_answer": predicted_answer,
            "correct": mra, "is_na_task": True,
            "question_type": sample["question_type"],
            "response": result["reasoning"],
            "trajectory": result["trajectory"], "token_usage": result["token_usage"],
            "frames_observed": result["frames_observed"],
        }

    correct_answer = sample["answer_id"]
    correct = float(predicted_answer == correct_answer)
    return {
        "key": sample_key, "video_id": video_id, "question": question,
        "correct_answer": correct_answer, "predicted_answer": predicted_answer,
        "correct": correct, "question_type": sample["question_type"],
        "response": result["reasoning"],
        "trajectory": result["trajectory"], "token_usage": result["token_usage"],
        "frames_observed": result["frames_observed"],
    }


def run_evaluation(
    dataset_config: DatasetConfig,
    output_dir: Path,
    eval_range: Optional[Tuple[int, int]] = None,
):
    run_evaluation_without_timestamps(
        dataset_config=dataset_config,
        output_dir=output_dir,
        process_sample_fn=_process_sample,
        model_name=config.GEMINI_VLM_MODEL_NAME,
        eval_range=eval_range,
        extra_metadata={
            "num_sampled_frames_per_step": config.NUM_SAMPLED_FRAMES_PER_STEP,
            "memory_buffer_size": config.MEMORY_BUFFER_SIZE,
            "max_iterations": config.MAX_ITERATIONS,
        },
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
