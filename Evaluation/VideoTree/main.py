from pathlib import Path
from typing import Optional, Tuple
import argparse

from . import config
from .videotree_core import VideoTree
from ..eval_utils import DatasetConfig, minerva_config, lvbench_config, vsibench_config, egoschema_config, run_evaluation_without_timestamps
from ..vsibench_utils import compute_mra


def _process_sample(sample, video_path: Path, asr_dir: Path, cache_dir: Path, question: str):
    video_id   = sample["video_id"]
    sample_key = sample["key"]
    is_na      = sample.get("is_na_task", False)

    agent = VideoTree(video_path, asr_dir, cache_dir=cache_dir)
    result = agent.run(question=question, is_na=is_na)

    if is_na:
        predicted_num = result["final_response"]
        gt_num = float(sample["ground_truth_text"])
        mra = compute_mra(predicted_num, gt_num) if predicted_num is not None else 0.0
        return {
            "key": sample_key, "video_id": video_id, "question": question,
            "correct_answer": gt_num, "predicted_answer": predicted_num,
            "correct": mra, "is_na_task": True,
            "question_type": sample["question_type"],
            "response": result["reasoning"],
            "confidence": result.get("confidence"), "trajectory": result["trajectory"],
            "token_usage": result["token_usage"], "frames_observed": result["frames_observed"],
        }

    correct_answer = sample["answer_id"]
    predicted_answer = result["final_response"]
    correct = float(predicted_answer == correct_answer)
    return {
        "key": sample_key, "video_id": video_id, "question": question,
        "correct_answer": correct_answer, "predicted_answer": predicted_answer,
        "correct": correct, "question_type": sample["question_type"],
        "response": result["reasoning"],
        "confidence": result.get("confidence"), "trajectory": result["trajectory"],
        "token_usage": result["token_usage"], "frames_observed": result["frames_observed"],
    }


def run_evaluation(
    dataset_config: DatasetConfig,
    output_dir: Path,
    eval_range: Optional[Tuple[int, int]] = None,
):
    cache_dir = dataset_config.video_dir.parent / "eva_clip_cache"

    run_evaluation_without_timestamps(
        dataset_config=dataset_config,
        output_dir=output_dir,
        process_sample_fn=lambda sample, vp, asr, question: _process_sample(sample, vp, asr, cache_dir, question),
        model_name=config.GEMINI_VLM_MODEL_NAME,
        eval_range=eval_range,
        extra_metadata={
            "sample_fps": config.SAMPLE_FPS,
            "init_cluster_num": config.INIT_CLUSTER_NUM,
            "max_breadth": config.MAX_BREADTH,
            "max_depth": config.MAX_DEPTH,
            "branch_width": config.BRANCH_WIDTH,
            "relevance_high_count_threshold": config.RELEVANCE_HIGH_COUNT_THRESHOLD,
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
