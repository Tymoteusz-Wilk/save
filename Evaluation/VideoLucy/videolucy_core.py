"""
VideoLucy: Deep Memory Backtracking for Long Video Understanding.

Reference: Zuo et al., NeurIPS 2025  (arXiv:2510.12422)
           https://videolucy.github.io

Pipeline (Algorithm 1):
  1. Sparse coarse memory initialisation  (Captioning Agent over full video)
  2. Localization Agent — find top-3 relevant periods + neighbourhood expansion
  3. Filter CM to sparse init CMsinit
  4. Answering Agent — answer from CMsinit
  5. Iterative backtracking loop (up to MAX_ITERATIONS):
       a. Localization + Instruction Agent — pick next period, get caption instruction
       b. Captioning Agent — re-caption period (fine) + caption sub-clips (ultra-fine)
       c. Answering Agent — answer from updated CM
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from decord import VideoReader, cpu
from google import genai
from PIL import Image

from . import config
from ..gemini_utils import generate_with_retry, pil_to_jpeg_part
from ..video_utils import load_transcript_range


# ---------------------------------------------------------------------------
# Prompts — verbatim from paper
# ---------------------------------------------------------------------------

# Captioning Agent — coarse memory (Appendix A.1 / repo demo.py line 28)
PROMPT_CAPTIONING_COARSE = (
    "Please observe and understand the given video carefully. Describe all the details "
    "of this video as comprehensively as possible in a smooth and coherent passage. "
    "Do not omit any details or prominent information. In addition, if there are any "
    "texts, subtitles, text overlays, or voice-overs in the video, you must explicitly "
    "and in detail describe them."
)

# Captioning Agent — fine/ultra-fine default (repo demo.py line 35)
# Used verbatim when no instruction is available; prepend instruction when available.
PROMPT_CAPTIONING_FINE = (
    "Please observe all the details in this video very carefully and provide a detailed "
    "and objective description of what is shown in the video. You should pay special "
    "attention to any visible texts, subtitles, text overlays, or voice-overs in the "
    "video to help you better understand the content of the video."
)

# Localization Agent — sparse coarse memory initialisation (mirrors repo's question_type_judge_prompt)
PROMPT_LOC_INIT = """\
The following provides a rough description of what's shown in the video during different time periods:
{memory}
Now, a question has been raised regarding this video.
{question}
Please read the given video content descriptions and the question in depth.
Since most of these descriptions are rather rough and some detailed information is lost, my task is to try my best to find the time periods related to the given question, and then provide more detailed descriptions of the video content of these time periods.
In order to assist me in completing my task, your task is to:
Based on the provided rough video descriptions, determine whether the given question allows me to provide a more confident answer by further observing the video content of two time periods.
If so, you should find out the time periods related to the question as much as possible and provide these relevant time periods so that I can review the content information of these video segments again to obtain more information and answer the question better.
For example, since there is no need for an overall understanding of large video segments, the following questions can obtain more accurate answers by carefully re-observing the video segments of two time periods:
(i) What color is Putin's tie between the interview with Antony Blinkoen and interview with Marie Yovanovitch?
(ii) How does the goalkeeper prevent Liverpool's shot from scoring at 81:38 in the video?
(iii) Who smashes the magic mirror?
On the contrary, for example, because an overall understanding of large video segments is required, it is difficult to obtain more accurate answers to the following questions by merely observing two video segments:
(i) What happens in the second half of the game?
(ii) What is the video about?
(iii) Which places has the protagonist of this video been to in total?
You should output in a strictly standardized dictionary format containing three key-value pairs:
"Flag": A bool. If you are very confident that you can provide the time periods according to the above requirements, set it as True. Otherwise, set it as False.
"Time Period": A list. If "Flag" is True, fill in the list with the most relevant two time periods, in the tuple format (start time, end time). If "Flag" is False, fill in "No Time Periods."
"Reason": A String. This string must be enclosed in double quotes. Show me your reasons for the time periods you provided.
No additional comments should be added within the dictionary.\
"""

# Localization + Instruction Agent — backtracking stage (Table 6)
PROMPT_LOC_INST = """\
There is currently a video with a total duration of {video_length} seconds.
The following gives a general description of what is shown in the video during certain time periods:
{memory}
Now, a question has been raised regarding this video.
{question}
Please read the given video content descriptions and the question in depth.
You do not need to answer this question.

IMPORTANT — the following time periods have already been searched and MUST NOT be selected:
{already_searched}

Your first task is to identify, based on the video content in each time period, the single time period that is most relevant to the question and that you think requires further elaboration of its video content details to make the answer to this question more explicit. This period must not appear in the already-searched list above.
In addition, assume there is now a caption model that can describe a given video according to your instruction.
Your second task is to consider what detailed content in the video of the time period you have selected you want the model to focus on describing, and provide your instruction.
For example, assume that the entire video segment is about an offensive play in a certain football game, and you want to focus on the passing situation of the football during this offensive play. The instruction you give to the model could be:
Please observe all the details in this video very carefully and provide a detailed and objective description of what is shown in the video. If this video is about an offensive play in a football match, you should focus particularly on the passing situation of the football during this offensive play.
Note that you should organize your instruction by referring to the language expressions in the above example.
You should output in a strictly standardized dictionary format containing three key-value pairs:
"Time Period": A list. Fill with the single most relevant period that has NOT already been searched, in the tuple format (start time, end time).
"Instruction": A String. This string must be enclosed in double quotes. Show me the instruction you want to give to the caption model for the second task.
"Reason": A String. This string must be enclosed in double quotes. Show me your reasons for the time period and instruction you provided.\
You must note that if an ordinal number appears in the provided question, in the vast majority of cases, you should not simply assume that
this ordinal number represents the ordinal of the provided time period. You need to focus on understanding the specific meaning of this
ordinal number within the question based on all the content descriptions.
"""

# Answering Agent — initial coarse memory call (mirrors repo's answer_with_coarse_memory_prompt)
PROMPT_ANSWERING_COARSE = """\
The following provides a rough description of what's shown in the video during different time periods:
{memory}
Note that since these descriptions are not very complete and detailed, some key information in the video segments of each time period may not all appear in these content descriptions.
This is an academic video understanding benchmark task. The following is the benchmark question to answer:
{question}
Please read the given video content descriptions and the question in depth, and determine whether you can accurately answer the given question solely based on the currently provided descriptions.
If you can answer it with absolute confidence, please answer this question and provide the time periods you are referring to. The answer you provide must have completely and absolutely objective support in the video descriptions. Do not make inferences arbitrarily.
If you think the current content descriptions of the video are still insufficient to accurately answer the question, please do not answer it and give me your reason.
Please output in a strictly standardized dictionary format containing four key-value pairs:
"Confidence": A boolean value. Set it to True if you are certain about the answer, and False if not.
"Answer": A string. This string must be enclosed in double quotes. When "Confidence" is True, fill in the correct answer; when "Confidence" is False, fill in "No Answer". This must be exactly one number, either the number of the option, if options are given, or the numeric answer to the question, if no options are given.
"Time Period": A list. When "Confidence" is True, fill in the list with time periods corresponding to the answer, each in the format of a tuple (start time, end time); when "Confidence" is False, fill in "No Time".
"Reason": A String. This string must be enclosed in double quotes. Show me your reasoning about your judgment. You need to ensure and check that your reasoning must be able to absolutely support your answer.
Note that no additional comments should be added within the dictionary. 
You must note that if an ordinal number appears in the provided question, in the vast majority of cases, you should not simply assume that
this ordinal number represents the ordinal of the provided time period. You need to focus on understanding the specific meaning of this
ordinal number within the question based on all the content descriptions.
You MUST output a valid JSON dictionary.
"""

# Answering Agent (Table 7)
PROMPT_ANSWERING = """\
There is currently a video with a total duration of {video_length} seconds.
The following gives a general description of what is shown in the video during certain time periods:
{memory}
This is an academic video understanding benchmark task. The following is the benchmark question to answer:
{question}
Please read the given video content descriptions and the question in depth, and determine whether you can accurately answer the given question solely based on the currently provided descriptions.
If you can answer it with absolute confidence, please answer this question and provide the time periods of the video content you are referring to. The answer you provide must have completely and absolutely objective support in the video descriptions. Do not make inferences arbitrarily.
If you think the current content descriptions of the video are still insufficient to accurately answer the question, please do not answer it and give me your reason.
Please output in a strictly standardized dictionary format containing four key-value pairs:
"Confidence": A boolean value. Set it to True if you are certain about the answer, and False if not.
"Answer": A string. This string must be enclosed in double quotes. When "Confidence" is True, fill in the correct answer option; when "Confidence" is False, fill in "No Answer". This must be exactly one number, either the number of the option, if options are given, or the numeric answer to the question, if no options are given.
"Time Period": A list. When "Confidence" is True, fill in the list with time periods corresponding to the answer, each in the format of a tuple (start time, end time); when "Confidence" is False, fill in "No Time".
"Reason": A String. This string must be enclosed in double quotes. Show me your reasoning about your judgment. You need to ensure and check that your reasoning must be able to absolutely support your answer.
No additional comments should be added within the dictionary.
You must note that if an ordinal number appears in the provided question, in the vast majority of cases, you should not simply assume that this ordinal number represents the ordinal of the provided time period. You need to focus on understanding the specific meaning of this ordinal number within the question based on all the content descriptions.\
"""

# Forced answering — separate prompt used when no confident answer after MAX_ITERATIONS
# Mirrors repo's must_answer_with_coarse_and_fine_memory_prompt: drops "Confidence",
# forces a best answer with only "Answer" / "Time Period" / "Reason".
PROMPT_FORCE_ANSWER = """\
There is currently a video with a total duration of {video_length} seconds.
The following gives a general description of what is shown in the video during certain time periods:
{memory}
This is an academic video understanding benchmark task. The following is the benchmark question to answer:
{question}
Please read and understand the given video content and question in depth. Strictly based on the video content, select the single best answer option. You must provide a best answer for this question.
Please note that if an ordinal number appears in the provided question, in most cases, the meaning of this ordinal number is not related to the ordinal of the provided time period. You need to focus on analyzing the meaning of this ordinal number.
Please output in a strictly standardized dictionary format containing three key-value pairs:
"Answer": A string. This string must be enclosed in double quotes. Your answer to the question, this must be exactly one number. If answer options are provided, return the number of the selected option. If no answer options are provided, return the numeric answer to the question.
"Time Period": A list. Fill in the list with time periods corresponding to the best answer, each in the format of a tuple (start time, end time).
"Reason": A String. This string must be enclosed in double quotes. Show me your reasoning about your judgment. You need to ensure and check that your reasoning must be able to absolutely support your answer.
No additional comments should be added within the dictionary.\
"""

STRICT_JSON_INSTRUCTION = """

Return ONLY a valid JSON object.
The response must start with { and end with }.
Do not wrap the JSON in markdown fences.
Do not add explanations before or after the JSON.
Use double quotes for all keys and string values.
Use JSON booleans true/false, not Python booleans True/False.
For "Time Period", use JSON arrays like [[120, 150]], not tuples like [(120, 150)] or strings like "120s-150s".
"""


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------

def _format_memory(CM: List[Dict]) -> str:
    """Format CM entries sorted by time for prompt injection."""
    sorted_cm = sorted(CM, key=lambda e: e["time_period"][0])
    lines = []
    for i, e in enumerate(sorted_cm):
        s, end = e["time_period"]
        lines.append(f"{i+1}. Time Period: from {s:.0f}s to {end:.0f}s. Content Description: {e['description']}")
    return "\n\n".join(lines)


def _format_already_searched(Srt: List[Tuple[float, float]]) -> str:
    if not Srt:
        return "None"
    return ", ".join(f"({s:.1f}s, {e:.1f}s)" for s, e in Srt)


def _coerce_time_periods(raw) -> List[Tuple[float, float]]:
    """Normalize model-returned time periods into (start, end) pairs."""
    if raw is None:
        return []
    if isinstance(raw, str):
        if raw.strip().lower().startswith("no time"):
            return []
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", raw)]
        return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
    if isinstance(raw, (int, float)):
        return []
    if isinstance(raw, (list, tuple)):
        if len(raw) >= 2 and all(isinstance(x, (int, float, str)) for x in raw[:2]):
            try:
                return [(float(str(raw[0]).rstrip("s")), float(str(raw[1]).rstrip("s")))]
            except (TypeError, ValueError):
                pass
        periods: List[Tuple[float, float]] = []
        for item in raw:
            periods.extend(_coerce_time_periods(item))
        return periods
    return []


# ---------------------------------------------------------------------------
# Dict parsing
# ---------------------------------------------------------------------------

def _parse_dict_response(text: str) -> Dict:
    """
    Robustly parse a Python/JSON dict from LLM output.
    Tries JSON → ast.literal_eval → brace-matching fallback.
    Mirrors the repo's parse_answer() but with deeper fallbacks.
    """
    candidates: List[str] = []
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    if stripped and not stripped.startswith("{") and any(k in stripped for k in ("Confidence", "Flag", "Time Period", "Answer")):
        candidates.append("{" + stripped)

    # Brace-matching scan (handles nested braces better than simple regex)
    for match in re.finditer(r"\{", text):
        start = match.start()
        depth = 0
        for i, ch in enumerate(text[start:]):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start: start + i + 1])
                    break

    for candidate in reversed(candidates):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        try:
            # Normalize JSON literals to Python before ast.literal_eval
            py_candidate = re.sub(r'\btrue\b', 'True', candidate)
            py_candidate = re.sub(r'\bfalse\b', 'False', py_candidate)
            py_candidate = re.sub(r'\bnull\b', 'None', py_candidate)
            parsed = ast.literal_eval(py_candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    fallback: Dict = {}
    source = stripped or text.strip()
    key_pattern = r"(?im)^\s*\"?(Confidence|Flag|Answer|Time Period|Instruction|Reason)\"?\s*:\s*"
    matches = list(re.finditer(key_pattern, source))
    for idx, match in enumerate(matches):
        key = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(source)
        value = source[start:end].strip().rstrip(",").strip()
        if key in {"Confidence", "Flag"}:
            fallback[key] = value.strip("\"'").lower() == "true"
        elif key == "Time Period":
            cleaned = value.strip()
            if cleaned.startswith("[") or cleaned.startswith("("):
                try:
                    fallback[key] = ast.literal_eval(cleaned)
                except Exception:
                    fallback[key] = cleaned
            else:
                fallback[key] = cleaned.strip("\"'")
        else:
            fallback[key] = value.strip().strip("\"'")
    if fallback:
        return fallback

    raise ValueError(f"Could not parse dict from response: {text!r}")


# ---------------------------------------------------------------------------
# Ordinal number check (mirrors repo's contains_ordinal_number in utils.py)
# ---------------------------------------------------------------------------

_ORDINAL_WORDS = {
    'first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth',
    'ninth', 'tenth', 'eleventh', 'twelfth', 'thirteenth', 'fourteenth',
    'fifteenth', 'sixteenth', 'seventeenth', 'eighteenth', 'nineteenth',
    'twentieth', 'thirtieth', 'fortieth', 'fiftieth', 'sixtieth', 'seventieth',
    'eightieth', 'ninetieth', 'hundredth', 'last',
    '1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th', '9th', '10th',
    '11th', '12th', '13th', '14th', '15th', '16th', '17th', '18th', '19th',
    '20th', '30th', '40th', '50th', '60th', '70th', '80th', '90th', '100th',
}

def _contains_ordinal(text: str) -> bool:
    return any(w in text.lower() for w in _ORDINAL_WORDS)


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def _extract_answer(answer_str: str, is_na: bool = False) -> Union[int, float]:
    """
    Map an answer string to appropriate type:
    - is_na=True: extract any numeric value and return as float
    - is_na=False: extract digit 0-4 (MCA choice index) and return as int
    - Otherwise → -1
    """
    s = str(answer_str).strip()

    if is_na:
        m = re.search(r"\b(-?\d+(?:\.\d+)?)\b", s)
        return float(m.group(1)) if m else -1

    # MCA: digit 0-4
    m = re.search(r"\b([0-4])\b", s)
    return int(m.group(1)) if m else -1


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class VideoLucy:
    """
    VideoLucy agent for long-form video QA.

    Instantiate once per video, call run(question) for each question.
    Coarse memory is question-agnostic and cached to disk.
    """

    def __init__(self, video_path: Path, asr_dir: Path):
        self.video_path = Path(video_path)
        self.asr_dir = asr_dir
        self.video_id = Path(video_path).stem

        metadata_reader = None
        try:
            metadata_reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
            self.total_frames = len(metadata_reader)
            self.video_fps = float(metadata_reader.get_avg_fps())
        except Exception as exc:
            raise ValueError(f"Cannot open video: {video_path}") from exc
        finally:
            if metadata_reader is not None:
                del metadata_reader

        if self.video_fps <= 0:
            raise ValueError(f"Invalid FPS ({self.video_fps}) for {video_path}")
        self.duration = self.total_frames / self.video_fps

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        self.client = genai.Client(api_key=api_key)

        # Detect dataset from path (heuristic)
        path_str = str(video_path).lower()
        if "lvbench" in path_str:
            self.Tc, self.Tf = self._temporal_scopes_lvbench(self.duration)
        else:
            self.Tc, self.Tf = self._temporal_scopes_minerva(self.duration)

        # Token tracking — split by phase
        self._pre_in_tok:   List[int] = []   # Gemini 2.0 Flash (coarse captioning)
        self._pre_out_tok:  List[int] = []
        self._pre_th_tok:   List[int] = []
        self._agent_in_tok:  List[int] = []  # Gemini 3.0 Flash (all reasoning calls)
        self._agent_out_tok: List[int] = []
        self._agent_th_tok:  List[int] = []

    # ------------------------------------------------------------------
    # Temporal scope selection
    # ------------------------------------------------------------------

    @staticmethod
    def _temporal_scopes_lvbench(duration: float) -> Tuple[float, float]:
        thresholds = config.LVBENCH_DURATION_THRESHOLDS
        tcs = config.LVBENCH_TC
        tfs = config.LVBENCH_TF
        for i, thr in enumerate(thresholds):
            if duration < thr:
                return float(tcs[i]), float(tfs[i])
        return float(tcs[-1]), float(tfs[-1])

    @staticmethod
    def _temporal_scopes_minerva(duration: float) -> Tuple[float, float]:
        thresholds = config.MINERVA_DURATION_THRESHOLDS
        tcs = config.MINERVA_TC
        tfs = config.MINERVA_TF
        for i, thr in enumerate(thresholds):
            if duration < thr:
                return float(tcs[i]), float(tfs[i])
        return float(tcs[-1]), float(tfs[-1])

    # ------------------------------------------------------------------
    # Token tracking
    # ------------------------------------------------------------------

    def _track(self, usage, preprocessing: bool = False) -> None:
        if usage:
            if preprocessing:
                self._pre_in_tok.append(usage.prompt_token_count or 0)
                self._pre_out_tok.append(usage.candidates_token_count or 0)
                self._pre_th_tok.append(usage.thoughts_token_count or 0)
            else:
                self._agent_in_tok.append(usage.prompt_token_count or 0)
                self._agent_out_tok.append(usage.candidates_token_count or 0)
                self._agent_th_tok.append(usage.thoughts_token_count or 0)

    # ------------------------------------------------------------------
    # Frame extraction
    # ------------------------------------------------------------------

    def _extract_frames(self, start_sec: float, end_sec: float, fps: float) -> List[Image.Image]:
        """
        Sample frames at `fps` between start_sec and end_sec.
        Returns up to MAX_FRAMES_PER_CLIP PIL images.
        """
        start_sec = max(0.0, start_sec)
        end_sec   = min(end_sec, self.duration)
        if start_sec >= end_sec:
            return []

        # Sample frames at strict uniform step, excluding endpoint (mirrors repo's get_video_frames)
        frame_indices = []
        t = start_sec
        while t < end_sec:
            frame_idx = int(round(t * self.video_fps))
            frame_idx = max(0, min(frame_idx, self.total_frames - 1))
            frame_indices.append(frame_idx)
            t += 1.0 / fps

        frames: List[Image.Image] = []
        decode_batch_size = 16
        for offset in range(0, len(frame_indices), decode_batch_size):
            batch_indices = frame_indices[offset:offset + decode_batch_size]
            reader = None
            try:
                reader = VideoReader(str(self.video_path), ctx=cpu(0), num_threads=1)
                raw_frames = reader.get_batch(batch_indices).asnumpy()
            finally:
                if reader is not None:
                    del reader

            frames.extend(
                Image.fromarray(raw_frames[i]).convert("RGB")
                for i in range(len(raw_frames))
            )
            del raw_frames

        return frames

    # ------------------------------------------------------------------
    # Captioning
    # ------------------------------------------------------------------

    def _transcript_for(self, start_sec: float, end_sec: float) -> str:
        return load_transcript_range(self.asr_dir, self.video_id, (start_sec, end_sec))

    def _caption_clip(self, frames: List[Image.Image], instruction: str,
                      transcript: str = "", model: str = config.GEMINI_VLM_MODEL_NAME) -> str:
        """Send frames + instruction (+ optional transcript) to Gemini, return caption text."""
        if not frames:
            return "[no frames]"
        full_instruction = instruction
        if transcript and "[No transcript available]" not in transcript:
            full_instruction += f"\n\nThe following speech and subtitles were transcribed from this clip:\n{transcript}"
        content = [full_instruction] + [
            pil_to_jpeg_part(f, max_width=None, quality=config.JPEG_QUALITY)
            for f in frames
        ]
        resp = generate_with_retry(
            self.client, model, content, temperature=config.TEMPERATURE,
            thinking_budget=config.THINKING_BUDGET
        )
        self._track(getattr(resp, "usage_metadata", None), preprocessing=(model == config.GEMINI_COARSE_MODEL))
        return resp.text or ""

    # ------------------------------------------------------------------
    # Coarse memory (cached)
    # ------------------------------------------------------------------

    def _cache_path(self) -> Path:
        cache_dir = self.video_path.parent.parent / "videolucy_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f"{self.video_path.stem}.json"

    def _build_coarse_memory(self) -> List[Dict]:
        """
        Caption the full video at coarse granularity (Tc-second clips, 1 FPS).
        Results are question-agnostic and cached to disk.
        """
        cache_path = self._cache_path()
        if cache_path.exists():
            with open(cache_path) as f:
                data = json.load(f)
            # Restore tuples (JSON serialises them as lists)
            for e in data:
                e["time_period"] = tuple(e["time_period"])
            print(f"[VideoLucy] Loaded {len(data)} coarse clips from cache ({cache_path.name})")
            return data

        Kc = max(1, math.ceil(self.duration / self.Tc))
        memory: List[Dict] = []
        for k in range(Kc):
            start = k * self.Tc
            end   = min((k + 1) * self.Tc, self.duration)
            frames = self._extract_frames(start, end, config.FPS_COARSE)
            transcript = self._transcript_for(start, end)
            caption = self._caption_clip(frames, PROMPT_CAPTIONING_COARSE, transcript=transcript, model=config.GEMINI_COARSE_MODEL)
            memory.append({"time_period": (start, end), "description": caption})
            print(f"[VideoLucy] Coarse clip {k+1}/{Kc} ({start:.0f}s-{end:.0f}s) captioned.")

        with open(cache_path, "w") as f:
            json.dump(memory, f)
        print(f"[VideoLucy] Coarse memory cached to {cache_path.name}")
        return memory

    # ------------------------------------------------------------------
    # Localization — init stage (Table 5)
    # ------------------------------------------------------------------

    def _localization_init(self, coarse_memory: List[Dict], question: str) -> List[Dict]:
        """
        Find the top-3 relevant coarse periods + ±1 neighbourhood expansion.
        Returns a subset of coarse_memory (3-9 entries).
        """
        prompt = PROMPT_LOC_INIT.format(
            memory=_format_memory(coarse_memory),
            question=question,
        ) + STRICT_JSON_INSTRUCTION
        resp = generate_with_retry(
            self.client, config.GEMINI_VLM_MODEL_NAME, [prompt], temperature=config.TEMPERATURE,
            thinking_budget=config.THINKING_BUDGET
        )
        self._track(getattr(resp, "usage_metadata", None))

        parsed = _parse_dict_response(resp.text or "")

        if not parsed.get("Flag", False):
            print("[VideoLucy] Localization init: Flag=False, using full coarse memory")
            return list(coarse_memory)

        raw_periods = _coerce_time_periods(parsed.get("Time Period", []))
        if not raw_periods:
            return list(coarse_memory)

        # Match each period to the nearest coarse clip by start time
        selected_indices: set = set()
        for p_start, _ in raw_periods[:config.INIT_TOP_K]:
            # Find nearest coarse clip
            best_i = min(range(len(coarse_memory)),
                         key=lambda i: abs(coarse_memory[i]["time_period"][0] - p_start))
            # Neighbourhood expansion: ±1
            for di in (-1, 0, 1):
                idx = best_i + di
                if 0 <= idx < len(coarse_memory):
                    selected_indices.add(idx)

        if not selected_indices:
            raise ValueError(f"Localization init: could not match any returned periods to coarse clips. Periods: {raw_periods}")

        return [coarse_memory[i] for i in sorted(selected_indices)]

    # ------------------------------------------------------------------
    # Localization + Instruction — backtracking stage (Table 6)
    # ------------------------------------------------------------------

    def _format_hierarchical_memory(
        self,
        coarse_memory: List[Dict],
        entire_fine_memories: List[List[Dict]],
        divided_fine_memories: List[List[Dict]],
    ) -> str:
        """
        Build hierarchical memory string (mirrors repo's get_single_related_time_prompt formatting):
        - Coarse entries not covered by a fine entire entry are shown normally
        - Fine entire entries replace their coarse counterpart
        - Fine divided entries are shown indented underneath
        """
        fine_time_periods = []
        for entire in entire_fine_memories:
            s = entire[0]["time_period"][0]
            e = entire[-1]["time_period"][1]
            fine_time_periods.append((s, e))

        total = [m for m in coarse_memory if tuple(m["time_period"]) not in fine_time_periods]
        for entire in entire_fine_memories:
            total += entire
        total = sorted(total, key=lambda m: m["time_period"][0])

        lines = []
        for i, mem in enumerate(total):
            s, e = mem["time_period"]
            lines.append(f"{i+1}. Time Period: from {s:.0f}s to {e:.0f}s. Content Description: {mem['description']}")
            if (s, e) in fine_time_periods:
                idx = fine_time_periods.index((s, e))
                divided = divided_fine_memories[idx]
                lines.append(f"Note that for the video within this time period from {s:.0f}s to {e:.0f}s, there is the following more detailed description:")
                for j, sub in enumerate(divided):
                    ss, se = sub["time_period"]
                    lines.append(f"    ({j+1}). Time Period: from {ss:.0f}s to {se:.0f}s. Content Description: {sub['description']}")
        return "\n\n".join(lines)

    def _format_full_memory(
        self,
        coarse_memory: List[Dict],
        entire_fine_memories: List[List[Dict]],
        divided_fine_memories: List[List[Dict]],
        entire_super_fine_memories: List[List[Dict]],
        divided_super_fine_memories: List[List[Dict]],
    ) -> str:
        """
        3-level hierarchical memory for the answering prompt (mirrors repo's
        answer_with_coarse_and_fine_memory_prompt):
          Level 1: coarse (not superseded) + fine entire
          Level 2: fine divided sub-clips
            Level 3: if a divided sub-clip is itself a super-fine period,
                     replace it with super-fine entire + super-fine divided
        """
        fine_periods = []
        for entire in entire_fine_memories:
            fine_periods.append((entire[0]["time_period"][0], entire[-1]["time_period"][1]))

        super_fine_periods = []
        for entire in entire_super_fine_memories:
            super_fine_periods.append((entire[0]["time_period"][0], entire[-1]["time_period"][1]))

        total = [m for m in coarse_memory if tuple(m["time_period"]) not in fine_periods]
        for entire in entire_fine_memories:
            total += entire
        total = sorted(total, key=lambda m: m["time_period"][0])

        lines = []
        for i, mem in enumerate(total):
            s, e = mem["time_period"]
            lines.append(f"{i+1}. Time Period: from {s:.0f}s to {e:.0f}s. Content Description: {mem['description']}")
            if (s, e) in fine_periods:
                fidx = fine_periods.index((s, e))
                divided = divided_fine_memories[fidx]
                lines.append(f"Note that for the video within this time period from {s:.0f}s to {e:.0f}s, there is the following more detailed description:")
                for j, sub in enumerate(divided):
                    ss, se = sub["time_period"]
                    if (ss, se) not in super_fine_periods:
                        lines.append(f"    ({j+1}). Time Period: from {ss:.0f}s to {se:.0f}s. Content Description: {sub['description']}")
                    else:
                        sfidx = super_fine_periods.index((ss, se))
                        sf_caption = entire_super_fine_memories[sfidx][0]["description"]
                        lines.append(f"    ({j+1}). Time Period: from {ss:.0f}s to {se:.0f}s. Content Description: {sf_caption}")
                        lines.append(f"    Note that for the video within this time period from {ss:.0f}s to {se:.0f}s, there is the following more detailed and accurate description:")
                        for k, ssub in enumerate(divided_super_fine_memories[sfidx]):
                            sss = ssub["time_period"][0]
                            lines.append(f"    [{k+1}]. Time Stamp: {sss:.0f}s. Content Description: {ssub['description']}")
        return "\n\n".join(lines)

    def _localization_and_instruction(
        self,
        coarse_memory: List[Dict],
        entire_fine_memories: List[List[Dict]],
        divided_fine_memories: List[List[Dict]],
        question: str,
        excluded: List[Tuple[float, float]],
    ) -> Dict:
        """
        Select the single most relevant period not already in excluded,
        and generate a captioning instruction for it.
        Returns: {"Time Period": [(s,e)], "Instruction": str, "Reason": str}
        """
        prompt = PROMPT_LOC_INST.format(
            video_length=f"{self.duration:.1f}",
            memory=self._format_hierarchical_memory(coarse_memory, entire_fine_memories, divided_fine_memories),
            question=question,
            already_searched=_format_already_searched(excluded),
        ) + STRICT_JSON_INSTRUCTION
        resp = generate_with_retry(
            self.client, config.GEMINI_VLM_MODEL_NAME, [prompt], temperature=config.TEMPERATURE,
            thinking_budget=config.THINKING_BUDGET
        )
        self._track(getattr(resp, "usage_metadata", None))

        try:
            return _parse_dict_response(resp.text or "")
        except ValueError as e:
            print(f"[VideoLucy] Warning: localization+instruction parse failed: {e}. Forcing final answer.")
            return {"Time Period": [], "Instruction": PROMPT_CAPTIONING_FINE, "Reason": str(e)}

    # ------------------------------------------------------------------
    # Answering Agent (Table 7)
    # ------------------------------------------------------------------

    def _answering_agent(
        self,
        CM: List[Dict],
        question: str,
        force: bool = False,
        coarse: bool = False,
        fine_history: Optional[Dict] = None,
        super_fine_history: Optional[Dict] = None,
    ) -> Dict:
        """
        Determine if the question can be answered from current CM.
        Coarse call uses flat memory format. Loop/force calls use the 3-level
        hierarchical format (mirrors repo's answer_with_coarse_and_fine_memory_prompt).
        Returns: {"Confidence": bool, "Answer": str, "Time Period": ..., "Reason": str}
        """
        if coarse:
            memory_str = _format_memory(CM)
        else:
            fh  = fine_history       or {"entire_memories": [], "divided_memories": []}
            sfh = super_fine_history or {"entire_memories": [], "divided_memories": []}
            memory_str = self._format_full_memory(
                CM,
                fh["entire_memories"],  fh["divided_memories"],
                sfh["entire_memories"], sfh["divided_memories"],
            )

        if force:
            base_prompt = PROMPT_FORCE_ANSWER.format(
                video_length=f"{self.duration:.1f}",
                memory=memory_str,
                question=question,
            ) + STRICT_JSON_INSTRUCTION
        elif coarse:
            base_prompt = PROMPT_ANSWERING_COARSE.format(
                memory=memory_str,
                question=question,
            ) + STRICT_JSON_INSTRUCTION
        else:
            base_prompt = PROMPT_ANSWERING.format(
                video_length=f"{self.duration:.1f}",
                memory=memory_str,
                question=question,
            ) + STRICT_JSON_INSTRUCTION

        resp = generate_with_retry(
            self.client, config.GEMINI_VLM_MODEL_NAME, [base_prompt], temperature=config.TEMPERATURE,
            thinking_budget=config.THINKING_BUDGET
        )
        self._track(getattr(resp, "usage_metadata", None))

        print(resp)
        return _parse_dict_response(resp.text or "")

    # ------------------------------------------------------------------
    # Clip subdivision helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _divide_into_clips(start: float, end: float, clip_dur: float, fps: float = config.FPS_FINE) -> List[Tuple[float, float]]:
        """
        Divide [start, end] into clips of clip_dur seconds.
        Mirrors repo's get_video_frames: drops the last clip if its duration
        is less than one frame's worth of time (1/fps).
        """
        clips = []
        t = start
        while t < end:
            clips.append((t, min(t + clip_dur, end)))
            t += clip_dur
        # Drop last clip if it's too short (< 1 frame at given fps)
        if clips and (clips[-1][1] - clips[-1][0]) < (1.0 / fps):
            clips.pop()
        return clips


    # ------------------------------------------------------------------
    # Main loop — Algorithm 1
    # ------------------------------------------------------------------

    def run(self, question: str, is_na: bool = False) -> Dict:
        """
        Run VideoLucy iterative backtracking on a multiple-choice question.

        Returns:
            final_response : int  (predicted answer index, -1 if extraction failed)
            reasoning      : str
            trajectory     : list of per-step dicts
            token_usage    : {"input_tokens", "output_tokens", "thoughts_tokens"}
            frames_observed: []
        """
        trajectory: List[Dict] = []

        # ----------------------------------------------------------------
        # Step 1: Build coarse memory
        # ----------------------------------------------------------------
        print(f"[VideoLucy] Building coarse memory (Tc={self.Tc}s, Tf={self.Tf}s, dur={self.duration:.0f}s)")
        coarse_memory = self._build_coarse_memory()

        # ----------------------------------------------------------------
        # Step 2: Try answering from full coarse memory (repo phase 2)
        # ----------------------------------------------------------------
        print(question)
        R = self._answering_agent(coarse_memory, question, coarse=True)
        final_answer = _extract_answer(R.get("Answer", ""), is_na=is_na) if R.get("Confidence") else -1
        final_R      = R
        trajectory.append({
            "phase": "coarse_answer",
            "CM_size": len(coarse_memory),
            "confidence": R.get("Confidence"),
            "answer": R.get("Answer"),
            "reason": R.get("Reason"),
        })
        print(f"[VideoLucy] Coarse answer: confidence={R.get('Confidence')}, answer={R.get('Answer')}")

        if R.get("Confidence"):
            return {
                "final_response": final_answer,
                "reasoning": final_R.get("Reason", ""),
                "trajectory": trajectory,
                "token_usage": {
                    "preprocessing": {
                        "input_tokens":    self._pre_in_tok,
                        "output_tokens":   self._pre_out_tok,
                        "thoughts_tokens": self._pre_th_tok,
                    },
                    "agent": {
                        "input_tokens":    self._agent_in_tok,
                        "output_tokens":   self._agent_out_tok,
                        "thoughts_tokens": self._agent_th_tok,
                    },
                },
                "frames_observed": [],
            }
        else:
            # ----------------------------------------------------------------
            # Step 3: Sparse coarse memory initialisation (localise + filter)
            # If question contains ordinal numbers, skip localisation and use
            # full coarse memory (mirrors repo's time_flag check).
            # ----------------------------------------------------------------
            time_flag = not _contains_ordinal(question)
            if time_flag:
                print("[VideoLucy] Running init localisation...")
                CMsinit = self._localization_init(coarse_memory, question)
                print(f"[VideoLucy] Sparse init: {len(CMsinit)} periods selected")
            else:
                print("[VideoLucy] Ordinal question detected — skipping localisation, using full coarse memory.")
                CMsinit = coarse_memory

        # Initialize memory storage
        fine_memory_history = {
            'time_periods': [],
            'entire_memories': [],
            'divided_memories': []
        }

        super_fine_memory_history = {
            'time_periods': [],
            'entire_memories': [],
            'divided_memories': []
        }

        # ----------------------------------------------------------------
        # Step 4: Iterative backtracking loop
        # ----------------------------------------------------------------
        for t in range(1, config.MAX_ITERATIONS + 1):
            print(f"[VideoLucy] Iteration {t}/{config.MAX_ITERATIONS}")

            # Localise + generate instruction
            excluded = (fine_memory_history['time_periods'] +
                        super_fine_memory_history['time_periods'])
            loc_inst = self._localization_and_instruction(
                CMsinit,
                fine_memory_history['entire_memories'],
                fine_memory_history['divided_memories'],
                question, excluded,
            )

            raw_period = loc_inst.get("Time Period", [])
            instruction = str(loc_inst.get("Instruction", PROMPT_CAPTIONING_FINE))

            periods = _coerce_time_periods(raw_period)
            if not periods:
                print(f"[VideoLucy] Warning: localization returned invalid Time Period {raw_period!r}; forcing final answer.")
                break
            period_start, period_end = periods[0]
            if period_start > period_end:
                period_start, period_end = period_end, period_start
            period_start = max(0.0, period_start)
            period_end   = min(period_end, self.duration)

            period = (period_start, period_end)
            print(f"[VideoLucy] Selected period: {period_start:.1f}s-{period_end:.1f}s | instruction: {instruction[:80]}")

            # Duration-based depth decision (mirrors repo's is_super_fine check)
            is_super_fine = (period_end - period_start) <= self.Tf

            # Repo prefixes instruction with explicit subtitle note
            caption_instruction = (
                "You should explicitly and in detail describe any visible subtitles, "
                "text overlays, or voice-overs in the video. In addition: " + instruction
            )

            # Entire memory — whole period re-captioned with targeted instruction
            entire_fps    = config.FPS_FINE if is_super_fine else config.FPS_COARSE
            mc_frames     = self._extract_frames(period_start, period_end, entire_fps)
            mc_transcript = self._transcript_for(period_start, period_end)
            mc            = self._caption_clip(mc_frames, caption_instruction, transcript=mc_transcript)
            entire_memory = [{"time_period": period, "description": mc}]
            print(f"[VideoLucy]  → entire memory captioned ({'super-fine' if is_super_fine else 'fine'}).")

            # Divided memory — sub-clips of the period at fine FPS
            subdiv_dur = config.TUF if is_super_fine else self.Tf
            sub_clips  = self._divide_into_clips(period_start, period_end, subdiv_dur)
            divided_memory = []
            for cs, ce in sub_clips:
                sub_frames     = self._extract_frames(cs, ce, config.FPS_FINE)
                sub_transcript = self._transcript_for(cs, ce)
                sub_desc       = self._caption_clip(sub_frames, caption_instruction, transcript=sub_transcript)
                divided_memory.append({"time_period": (cs, ce), "description": sub_desc})
            print(f"[VideoLucy]  → {len(divided_memory)} divided sub-clip(s) captioned.")

            # Store in the appropriate history (fine vs super-fine)
            history = super_fine_memory_history if is_super_fine else fine_memory_history
            if period in history["time_periods"]:
                print(
                    f"[VideoLucy] Warning: localization repeated already-explored period {period}; "
                    "using existing memory and continuing."
                )
            else:
                history["time_periods"].append(period)
                history["entire_memories"].append(entire_memory)
                history["divided_memories"].append(divided_memory)

            # Answer with full hierarchical memory
            R = self._answering_agent(
                CMsinit, question,
                fine_history=fine_memory_history,
                super_fine_history=super_fine_memory_history,
            )
            final_answer = _extract_answer(R.get("Answer"), is_na=is_na) if R.get("Confidence") else -1
            final_R      = R

            trajectory.append({
                "phase": f"iter_{t}",
                "period": period,
                "instruction": instruction,
                "confidence": R.get("Confidence"),
                "answer": R.get("Answer"),
                "reason": R.get("Reason"),
            })
            print(f"[VideoLucy] Iter {t} answer: confidence={R.get('Confidence')}, answer={R.get('Answer')}")

            if R.get("Confidence"):
                break

        # ----------------------------------------------------------------
        # Forced final answer if still no confident extraction
        # ----------------------------------------------------------------
        if final_answer == -1:
            print("[VideoLucy] No confident answer — forcing final answer call.")
            forced_R = self._answering_agent(
                coarse_memory, question, force=True,
                fine_history=fine_memory_history,
                super_fine_history=super_fine_memory_history,
            )
            final_answer = _extract_answer(forced_R.get("Answer", ""), is_na=is_na)
            final_R = forced_R
            trajectory.append({
                "phase": "forced_answer",
                "answer": forced_R.get("Answer"),
                "reason": forced_R.get("Reason"),
            })
            print(f"[VideoLucy] Forced answer: {final_answer}")

        return {
            "final_response": final_answer,
            "reasoning": final_R.get("Reason", ""),
            "trajectory": trajectory,
            "token_usage": {
                "preprocessing": {
                    "input_tokens":    self._pre_in_tok,
                    "output_tokens":   self._pre_out_tok,
                    "thoughts_tokens": self._pre_th_tok,
                },
                "agent": {
                    "input_tokens":    self._agent_in_tok,
                    "output_tokens":   self._agent_out_tok,
                    "thoughts_tokens": self._agent_th_tok,
                },
            },
            "frames_observed": [],
        }
