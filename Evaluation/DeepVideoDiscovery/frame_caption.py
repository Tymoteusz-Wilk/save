import json
import os
import cv2
from typing import Dict, List, Tuple

from pathlib import Path

from ..video_utils import load_transcript_range

from . import config
from google import genai
from google.genai import types
from ..gemini_utils import generate_with_retry

# --------------------------------------------------------------------------- #
#                              Prompt templates                               #
# --------------------------------------------------------------------------- #


CAPTION_PROMPT = """There are consecutive frames from a video. Please understand the video clip with the given transcript then output JSON in the template below.

Transcript of current clip:
TRANSCRIPT_PLACEHOLDER

Output template:
{
  "clip_start_time": "CLIP_START_TIME",
  "clip_end_time": "CLIP_END_TIME",
  "subject_registry": {
    <subject_i>: {
      "name": <fill with short identity if name is unknown>,
      "appearance": <list of appearance descriptions>,
      "identity": <list of identity descriptions>,
      "first_seen": <timestamp>
    },
    ...
  },
  "clip_description": <smooth and detailed natural narration of the video clip>
}

Remember your output MUST be a valid JSON.
"""


MERGE_PROMPT = """You are given several partial `new_subject_registry` JSON objects extracted from different clips of the *same* video. They may contain duplicated subjects with slightly different IDs or descriptions.

Task:
1. Merge these partial registries into one coherent `subject_registry`.
2. Preserve all unique subjects.
3. If two subjects obviously refer to the same person, merge them
   (keep earliest `first_seen` time and union all fields).

Input (list of JSON objects):
REGISTRIES_PLACEHOLDER

Return *only* the merged `subject_registry` JSON object.
"""

# --------------------------------------------------------------------------- #
#                               Helper utils                                  #
# --------------------------------------------------------------------------- #
def convert_seconds_to_hhmmss(seconds: float) -> str:
    h = int(seconds // 3600)
    seconds %= 3600
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{h:02}:{m:02}:{s:02}"


def gather_frames_from_time_ranges(
    frame_folder: str, time_ranges: List[Tuple[int, int, str]]
) -> Dict[str, Dict]:
    """Return a dict keyed by 't1_t2' -> {files, transcript}."""
    frame_files = sorted(
        [f for f in os.listdir(frame_folder) if f.endswith(".jpg")],
        key=lambda x: float(x.split("_n")[-1].rstrip(".jpg")),
    )
    result = {}
    for t1, t2, text in time_ranges:
        files = frame_files[t1 : t2 + 1]
        result[f"{t1}_{t2}"] = {
            "files": [os.path.join(frame_folder, f) for f in files],
            "transcript": text or "No transcript.",
        }
    return result

def gather_clip_frames(
    video_path: Path, clip_secs: int, asr_dir: Path
) -> List[Tuple[str, Dict]]:
    """
    Divide video into fixed-duration clips using cv2.VideoCapture directly.
    
    Args:
        video_path: Path to the video file
        clip_secs: Duration of each clip in seconds
        asr_dir: Directory containing ASR JSON files
        
    Returns:
        List of tuples (timestamp_key, {
            "video_path": str,
            "start_time": float,
            "end_time": float,
            "frame_timestamps": list[float],  # Timestamps of frames to sample within clip
            "transcript": str,
            "fps": float
        })
    """

    # Open video to get metadata
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    cap.release()
    
    
    result = []
    
    # Iterate over fixed-length clips
    clip_start = 0
    while clip_start < duration:
        clip_end = min(clip_start + clip_secs, duration)
        
        # Extract video_id from video_path (filename without extension)
        video_id = video_path.stem
        transcript = load_transcript_range(asr_dir, video_id, (int(clip_start), int(clip_end)), include_timestamps=False)
        
        # Sample frames within this clip at config.VIDEO_FPS rate
        frame_interval = 1.0 / config.VIDEO_FPS  # Time between frames
        frame_timestamps = []
        current_ts = clip_start
        while current_ts <= clip_end:
            frame_timestamps.append(current_ts)
            current_ts += frame_interval
        
        result.append((
            f"{int(clip_start)}_{int(clip_end)}", 
            {
                "video_path": str(video_path),
                "start_time": clip_start,
                "end_time": clip_end,
                "frame_timestamps": frame_timestamps,
                "transcript": transcript,
                "fps": fps
            }
        ))
        
        clip_start = clip_end
    
    return result


# --------------------------------------------------------------------------- #
#                   Subtitle (.srt) parsing helper function                    #
# --------------------------------------------------------------------------- #
def _timestamp_to_seconds(ts: str) -> float:
    """Convert 'HH:MM:SS,mmm' to seconds (float)."""
    hh, mm, rest = ts.split(":")
    ss, ms = rest.split(",")
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0


def parse_srt_to_dict(srt_path: str) -> Dict[str, str]:
    """
    Parse an .srt file and return a mapping
    '{startSec_endSec}': 'subtitle text'.
    """
    if not os.path.isfile(srt_path):
        return {}

    result: Dict[str, str] = {}
    with open(srt_path, "r", encoding="utf-8") as fh:
        lines = [l.rstrip("\n") for l in fh]

    idx = 0
    n = len(lines)
    while idx < n:
        # Skip sequential index if present
        if lines[idx].strip().isdigit():
            idx += 1
        if idx >= n:
            break

        # Time-range line
        if "-->" not in lines[idx]:
            idx += 1
            continue
        start_ts, end_ts = [t.strip() for t in lines[idx].split("-->")]
        start_sec = int(_timestamp_to_seconds(start_ts))
        end_sec = int(_timestamp_to_seconds(end_ts))
        idx += 1

        # Collect subtitle text (may span multiple lines)
        subtitle_lines: List[str] = []
        while idx < n and lines[idx].strip():
            subtitle_lines.append(lines[idx].strip())
            idx += 1
        subtitle = " ".join(subtitle_lines)
        key = f"{start_sec}_{end_sec}"
        if key in result:  # append if duplicate key
            result[key] += " " + subtitle
        else:
            result[key] = subtitle
        # Skip blank line separating entries
        idx += 1
    return result


# --------------------------------------------------------------------------- #
#                        LLM wrappers (single clip)                           #
# --------------------------------------------------------------------------- #
def _caption_clip(task: Tuple[str, Dict], caption_ckpt_folder) -> Tuple[str, dict, dict]:
    """LLM call for one clip using Gemini. Returns (timestamp_key, parsed_json, usage_metadata)."""
    timestamp, info = task
    video_path = info["video_path"]
    start_time = info["start_time"]
    end_time = info["end_time"]
    frame_timestamps = info["frame_timestamps"]
    transcript = info["transcript"]
    fps = info["fps"]

    clip_start_time = convert_seconds_to_hhmmss(start_time)
    clip_end_time = convert_seconds_to_hhmmss(end_time)

    usage_metadata = {"input_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0}

    if os.path.exists(os.path.join(caption_ckpt_folder, f"{timestamp}.json")):
        # If the caption already exists, skip processing
        with open(os.path.join(caption_ckpt_folder, f"{timestamp}.json"), "r") as f:
            return timestamp, json.load(f), usage_metadata

    # Extract frames from video at specified timestamps
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return timestamp, {}, usage_metadata
    
    frames_data = []
    for ts in frame_timestamps:
        frame_idx = int(ts * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            # Encode to JPEG bytes
            _, buffer = cv2.imencode('.jpg', frame)
            frames_data.append(buffer.tobytes())
    cap.release()

    if not frames_data:
        return timestamp, {}, usage_metadata


    # Prepare caption prompt
    caption_prompt = CAPTION_PROMPT.replace(
        "TRANSCRIPT_PLACEHOLDER", transcript).replace(
        "CLIP_START_TIME", clip_start_time).replace(
        "CLIP_END_TIME", clip_end_time)

    # Call Gemini API with retry
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set.")
        return timestamp, {}, usage_metadata
    
    client = genai.Client(api_key=api_key)

    try:
        # Build multimodal content
        print(caption_prompt)
        print(f"Timestamp: {timestamp}")
        content_parts = [types.Part(text=caption_prompt)]
        for frame_bytes in frames_data:
            content_parts.append(
                types.Part(
                    inline_data=types.Blob(
                        mime_type="image/jpeg",
                        data=frame_bytes
                    )
                )
            )

        response = generate_with_retry(client, config.GEMINI_COARSE_MODEL, content_parts)

        if response.usage_metadata:
            usage_metadata["input_tokens"] = response.usage_metadata.prompt_token_count or 0
            usage_metadata["output_tokens"] = response.usage_metadata.candidates_token_count or 0
            usage_metadata["thoughts_tokens"] = response.usage_metadata.thoughts_token_count or 0

        resp = response.text

        print(resp)
        
        if resp:
            resp = resp.replace("\u2018", "'").replace("\u2019", "'")
            resp = resp.replace("\u201c", '"').replace("\u201d", '"')
            # Strip markdown code fences (Gemini sometimes wraps JSON in ```json ... ```)
            resp = resp.strip()
            if resp.startswith("```"):
                lines = resp.split("\n")
                resp = "\n".join(lines[1:] if lines[0].startswith("```") else lines)
                if resp.endswith("```"):
                    resp = resp[: resp.rfind("```")]
                resp = resp.strip()
            parsed = json.loads(resp)
            
            # Handle case where Gemini returns a list instead of a single object
            if isinstance(parsed, list) and len(parsed) > 0:
                parsed = parsed[0]
            elif isinstance(parsed, list) and len(parsed) == 0:
                return timestamp, {}, usage_metadata

            parsed["clip_description"] += f"\n\nTranscript during this video clip: {transcript}."
            resp = json.dumps(parsed)
            with open(os.path.join(caption_ckpt_folder, f"{timestamp}.json"), "w") as f:
                f.write(resp)
            return timestamp, parsed, usage_metadata
    except (json.JSONDecodeError, Exception) as e:
        print(f"Error processing clip {timestamp}: {e}")
    
    return timestamp, {}, usage_metadata


# --------------------------------------------------------------------------- #
#                  LLM wrapper – merge subject registries                     #
# --------------------------------------------------------------------------- #
def merge_subject_registries(registries: List[dict]) -> Tuple[dict, dict]:
    """Ask Gemini to merge all `new_subject_registry` dicts. Returns (merged_registry, usage_metadata)."""
    usage_metadata = {"input_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0}
    if not registries:
        return {}, usage_metadata

    # Prepare merge prompt
    merge_prompt = MERGE_PROMPT.replace(
        "REGISTRIES_PLACEHOLDER", json.dumps(registries)
    )

    # Call Gemini API with retry
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set.")
        return {}, usage_metadata
    
    client = genai.Client(api_key=api_key)

    try:
        response = generate_with_retry(client, config.GEMINI_COARSE_MODEL, [merge_prompt])
        
        if response.usage_metadata:
            usage_metadata["input_tokens"] = response.usage_metadata.prompt_token_count or 0
            usage_metadata["output_tokens"] = response.usage_metadata.candidates_token_count or 0
            usage_metadata["thoughts_tokens"] = response.usage_metadata.thoughts_token_count or 0

        resp = response.text
        
        if resp:
            resp = resp.strip()
            if resp.startswith("```"):
                lines = resp.split("\n")
                resp = "\n".join(lines[1:] if lines[0].startswith("```") else lines)
                if resp.endswith("```"):
                    resp = resp[: resp.rfind("```")]
                resp = resp.strip()
            return json.loads(resp), usage_metadata
    except (json.JSONDecodeError, Exception) as e:
        print(f"Error merging subject registries: {e}")
    
    return {}, usage_metadata


def process_video(
    video_path: Path,
    output_caption_folder: Path,
    asr_dir: Path
) -> dict:
    total_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0
    }
    
    caption_ckpt_folder = os.path.join(output_caption_folder, "ckpt")
    os.makedirs(caption_ckpt_folder, exist_ok=True)

    clips = gather_clip_frames(video_path, config.CLIP_SECS, asr_dir)

    # Process clips sequentially
    results = []
    for clip in clips:
        timestamp, parsed, usage = _caption_clip(clip, caption_ckpt_folder)
        results.append((timestamp, parsed))
        
        # Accumulate usage
        total_usage["input_tokens"] += usage.get("input_tokens", 0)
        total_usage["output_tokens"] += usage.get("output_tokens", 0)
        total_usage["thoughts_tokens"] += usage.get("thoughts_tokens", 0)

    # Save per-clip JSON
    partial_registries = []
    frame_captions = {}
    results = sorted(results, key=lambda x: float(x[0].split("_")[0]))
    for ts, parsed in results:
        if parsed:
            frame_captions[ts] = {
                "caption": parsed["clip_description"],
            }
            partial_registries.append(parsed["subject_registry"])

    # Merge subject registries
    merged_registry, merge_usage = merge_subject_registries(partial_registries)
    
    # Accumulate usage from merge step
    total_usage["input_tokens"] += merge_usage.get("input_tokens", 0)
    total_usage["output_tokens"] += merge_usage.get("output_tokens", 0)
    total_usage["thoughts_tokens"] += merge_usage.get("thoughts_tokens", 0)
    
    frame_captions["subject_registry"] = merged_registry

    with open(
        os.path.join(output_caption_folder, "captions.json"), "w"
    ) as f:
        json.dump(frame_captions, f, indent=4)
        
    return total_usage


def process_video_lite(
    output_caption_folder: str,
    subtitle_file_path: str,
):
    """
    Process video in LITE_MODE using SRT subtitles.
    """
    captions = parse_srt_to_dict(subtitle_file_path)
    frame_captions = {}
    for key, text in captions.items():
        frame_captions[key] = {
            "caption": f"\n\nTranscript during this video clip: {text}.",
        }
    frame_captions["subject_registry"] = {}
    with open(
        os.path.join(output_caption_folder, "captions.json"), "w"
    ) as f:
        json.dump(frame_captions, f, indent=4)
        