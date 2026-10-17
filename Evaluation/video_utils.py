import json
from typing import List, Callable, Tuple
from pathlib import Path

def format_timestamp(seconds: float) -> str:
    seconds = int(round(seconds))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def load_transcript(asr_dir: str, video_id: str, timestamps: List[float], include_timestamps: bool = True) -> str:
    """Load ASR transcript for segments containing any of the given timestamps."""
    if not asr_dir:
        return "[No transcript available]"
    


    def condition(start, end):
        return (not timestamps) or any([start <= timestamp <= end for timestamp in timestamps])


    asr_file = Path(asr_dir) / f"{video_id}.json"

    return load_transcript_with_condition(asr_file, condition, include_timestamps)


def load_transcript_file(asr_file: Path, timestamps: List[float], include_timestamps: bool = True) -> str:
    """Load ASR transcript for segments containing any of the given timestamps."""
    def condition(start, end):
        return (not timestamps) or any([start <= timestamp <= end for timestamp in timestamps])
    
    return load_transcript_with_condition(asr_file, condition, include_timestamps)


def load_transcript_file_range(asr_file: Path, range: Tuple[float, float], include_timestamps: bool = True) -> str:
    """Load ASR transcript for segments overlapping with the given time range."""
    range_start, range_end = range
    
    def condition(start, end):
        return range_start <= end and range_end >= start
    

    return load_transcript_with_condition(asr_file, condition, include_timestamps)


def load_transcript_range(asr_dir: str, video_id: str, range: Tuple[float, float], include_timestamps: bool = True) -> str:
    """Load ASR transcript for segments overlapping with the given time range."""
    range_start, range_end = range

    if not asr_dir:
        return "[No transcript available]"
    
    def condition(start, end):
        return range_start <= end and range_end >= start
    
    asr_file = Path(asr_dir) / f"{video_id}.json"
    return load_transcript_with_condition(asr_file, condition, include_timestamps)


def load_transcript_with_condition(asr_file: Path, condition: Callable[[float, float], bool], include_timestamps: bool = True) -> str:
    """Load ASR transcript for a video based on a condition function.
    
    Args:
        asr_dir: Directory containing ASR JSON files
        video_id: Video identifier
        condition: Function taking (start, end) timestamps and returning True if segment should be included
        include_timestamps: Whether to include start and end timestamps in the output (default: True)
        
    Returns:
        Formatted transcript string or error message
    """
    if not asr_file.exists():
        return "[No transcript available]"
    
    try:
        with open(asr_file, 'r', encoding='utf-8') as f:
            asr_data = json.load(f)
        
        segments = asr_data.get("segments", [])
        if not segments:    
            return "[No transcript available]"
        
        lines = []
        
        for seg in segments:
            start = seg['start']
            end = seg['end']
            text = seg['text']

            if condition(start, end):
                if include_timestamps:
                    lines.append(f"[{start:5.1f}–{end:5.1f}] {text}")
                else:
                    lines.append(text)
        
        if not lines:
            return "[No transcript available]"


        return "\n".join(lines)
    except Exception as e:
        print(f"Error loading transcript for {asr_file}: {e}")
        return "[No transcript available]"

