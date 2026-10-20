# SAVE: Less is More in Agentic Video Reasoning

[![arXiv](https://img.shields.io/badge/arXiv-Coming%20Soon-B31B1B?logo=arxiv&logoColor=white&style=for-the-badge)](https://arxiv.org/abs/XXXX.XXXXX)
[![Project page](https://img.shields.io/badge/Project-Page-245A9B?logo=githubpages&logoColor=white&style=for-the-badge)](https://tymoteusz-wilk.github.io/save-project-page/)

<!-- Replace the placeholder arXiv URL above when the paper is available. -->

This is the official repository for the paper **SAVE: Less is More in Agentic Video Reasoning**.

The repository includes the code for SAVE and its ablations in [`Evaluation/SAVE/`](Evaluation/SAVE/), all baseline reimplementations used in the paper in [`Evaluation/`](Evaluation/), and the synthetic periodic-video dataset generator in [`SyntheticDataGeneration/video_data_generation.py`](SyntheticDataGeneration/video_data_generation.py).

Run commands from the repository root. Install the Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Synthetic Dataset

To generate the synthetic dataset, run `python -m SyntheticDataGeneration.video_data_generation --output_dir /path/to/SyntheticDataset`. The resulting folder contains `dataset.json` and `Videos/`, and can be used directly in the evaluation.

## Run an evaluation

To evaluate a method, first set your Gemini API key in the same shell:

```bash
export GEMINI_API_KEY="your-api-key"
```

Use `python -m Evaluation.<Method>.<script>`, with **one dataset folder** and a **results directory**. The dataset folder is the root containing the annotation file and its `Videos/` directory; it is not the path to an individual video or the annotation file. The results directory receives `evaluation_results.json` and can be created by the evaluator.

```bash
python -m Evaluation.VideoAgent.main \
  --minerva_folder /path/to/Minerva \
  --result_dir /path/to/results/videoagent-minerva
```

### Supported methods

- **SAVE and ablations:** `Evaluation.SAVE.save`, `Evaluation.SAVE.save_non_adaptive`, `Evaluation.SAVE.active_exploration_baseline`, and `Evaluation.SceneAwareOneShot.main`.
- **Reimplemented baselines:** `Evaluation.AIR.main`, `Evaluation.DeepVideoDiscovery.main`, `Evaluation.MRVideo.main`, `Evaluation.VideoAgent.main`, `Evaluation.VideoCuriousAgent.main`, `Evaluation.VideoLucy.main`, and `Evaluation.VideoTree.main`.
- **Gemini baselines:** `Evaluation.Gemini.evaluation` and `Evaluation.Gemini.controlled_evaluation` (the latter also requires `--save_eval` pointing to a SAVE results JSON file).

Replace the module name and dataset flag as needed; for example, `python -m Evaluation.SAVE.save --vsibench_folder /path/to/VSIBench --result_dir /path/to/results/save-vsibench`. Use a separate results directory for each method and dataset so existing checkpoints are not mixed.

### Supported datasets

| Dataset flag | Required file in the dataset folder | Video location |
| --- | --- | --- |
| `--minerva_folder` | `minerva.json` | `Videos/<video_id>.*` or `Videos_mp4/<video_id>.mp4` |
| `--lvbench_folder` | `video_info.meta.jsonl` | `Videos/<video_id>.*` or `Videos_mp4/<video_id>.mp4` |
| `--vsibench_folder` | `test.jsonl` | `Videos/<dataset_source>/<video_id>.*` |
| `--egoschema_folder` | `egoschema.json` | `Videos/<video_id>.*` |
| `--synthetic_folder` | `dataset.json` | `Videos/<video_id>.mp4` |

For Minerva and LVBench, `Videos_mp4/` can hold optional MP4 conversions of videos in `Videos/` (same name different extension); the evaluator prefers a converted copy when present and otherwise uses the original video. The `Video_mp4` directory is optional.

### Transcripts

For Minerva, place `minerva.json` in the dataset folder and run `python Evaluation/minerva_download.py --out_folder /path/to/Minerva`. This downloads missing videos and uses Whisper's `medium` model on CUDA to write `Videos/asr_json/<video_id>.json`. Each transcript contains timestamped `segments` with `start`, `end`, and `text` fields. LVBench can use transcripts in the same format and location.

For Minerva and LVBench, every listed method except the two Gemini direct-video baselines is set up to use these transcript files when present; no extra evaluation flag is needed. Evaluation does not generate transcripts.

Video lookup supports `.mp4`, `.mkv`, and `.webm` for raw videos. All methods accept Minerva, LVBench, VSIBench, and EgoSchema. `Evaluation.SAVE.save` and `Evaluation.SceneAwareOneShot.main` additionally accept the synthetic dataset; Run `python -m Evaluation.<Method>.<script> --help` for the exact flags.
