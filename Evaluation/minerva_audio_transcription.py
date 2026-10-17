import json
import whisper

from pathlib import Path

def transcribe_video(video_path: Path, asr_path: Path, model):
    if asr_path.exists():
        print(f"ASR exists, skipping: {asr_path.name}")
        return

    print(f"Transcribing: {video_path.name}")

    result = model.transcribe(str(video_path))

    seg_list = []
    for seg in result["segments"]:
        seg_list.append(
            {
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "text": seg["text"].strip(),
            }
        )
    
    asr_obj = {
        "video": video_path.name,
        "language": result.get("language", "en"),
        "segments": seg_list,
    }

    with asr_path.open("w", encoding="utf-8") as f:
        json.dump(asr_obj, f, ensure_ascii=False, indent=2)

    print(f"Saved ASR: {asr_path.name}")
