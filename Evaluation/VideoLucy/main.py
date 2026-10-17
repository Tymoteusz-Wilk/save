import argparse
from pathlib import Path
from typing import Optional, Tuple

from . import config
from .videolucy_core import VideoLucy
from ..eval_utils import DatasetConfig, minerva_config, lvbench_config, vsibench_config, egoschema_config, run_evaluation_without_timestamps
from ..vsibench_utils import compute_mra


def _process_sample(sample, video_path: Path, asr_dir: Path, question: str) -> dict:
    video_id    = sample["video_id"]
    sample_key  = sample["key"]
    is_na       = sample.get("is_na_task", False)

    agent = VideoLucy(video_path, asr_dir)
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
            "trajectory": result["trajectory"], "token_usage": result["token_usage"],
            "frames_observed": result["frames_observed"],
        }

    correct_ans = sample["answer_id"]
    predicted = result["final_response"]
    correct = float(predicted == correct_ans)
    return {
        "key": sample_key, "video_id": video_id, "question": question,
        "correct_answer": correct_ans, "predicted_answer": predicted,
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
            "max_iterations": config.MAX_ITERATIONS,
            "tuf": config.TUF,
            "fps_coarse": config.FPS_COARSE,
            "fps_fine": config.FPS_FINE,
            "lvbench_tc": config.LVBENCH_TC,
            "lvbench_tf": config.LVBENCH_TF,
            "minerva_tc": config.MINERVA_TC,
            "minerva_tf": config.MINERVA_TF,
        },
    )


def main():
    parser = argparse.ArgumentParser(description="VideoLucy evaluation")
    parser.add_argument("--minerva_folder", type=str, default=None)
    parser.add_argument("--lvbench_folder", type=str, default=None)
    parser.add_argument("--vsibench_folder", type=str, default=None)
    parser.add_argument("--egoschema_folder", type=str, default=None)
    parser.add_argument("--result_dir", type=str, required=True)
    parser.add_argument("--eval_range", type=int, nargs=2, default=None,
                        metavar=("START", "STOP"), help="Evaluate samples [START, STOP)")
    args = parser.parse_args()

    if args.minerva_folder:
        cfg = minerva_config(Path(args.minerva_folder))
    elif args.lvbench_folder:
        cfg = lvbench_config(Path(args.lvbench_folder))
    elif args.vsibench_folder:
        cfg = vsibench_config(Path(args.vsibench_folder))
    elif args.egoschema_folder:
        cfg = egoschema_config(Path(args.egoschema_folder))
    else:
        raise ValueError("Provide --minerva_folder, --lvbench_folder, --vsibench_folder or --egoschema_folder.")

    eval_range = tuple(args.eval_range) if args.eval_range else None
    run_evaluation(cfg, Path(args.result_dir), eval_range=eval_range)


if __name__ == "__main__":
    main()
