import json
import os

from pathlib import Path

import argparse

from yt_dlp import YoutubeDL    

from minerva_audio_transcription import transcribe_video
import whisper

def iter_examples(obj):
    for instance in obj:
        yield instance['video_id']

def collect_unique_video_ids(json_path: Path):
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    video_ids = {ex for ex in iter_examples(data)}
    return sorted(video_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_folder", type=str, help="Path to which dataset should be downloaded")
    args = parser.parse_args()

    data_root = Path(args.out_folder)
    video_dir = data_root / "Videos"
    minerva_json = data_root / "minerva.json"
    
    os.makedirs(video_dir, exist_ok=True)

    print(f"Loading video IDs from {minerva_json} ...")
    video_ids = collect_unique_video_ids(minerva_json)
    print(f"Found {len(video_ids)} unique video_ids.")

    ydl_opts = {
        "outtmpl": str(video_dir / "%(id)s.%(ext)s"),
        "format": "bv*+ba/best",  # best video+audio, fallback to best
        "ignoreerrors": True,     # don't crash on 404 / copyright
        "noplaylist": True,
        "ignoreconfig": True
    }

    num_existing = 0
    num_downloaded = 0
    num_failed = 0

    with YoutubeDL(ydl_opts) as ydl:
        for i, vid in enumerate(video_ids, start=1):
            # Check if any file with this ID already exists (any extension)
            if any(video_dir.glob(f"{vid}.*")):
                print(f"[{i}/{len(video_ids)}] SKIP  {vid} (already present)")
                num_existing += 1
                continue

            url = f"https://www.youtube.com/watch?v={vid}"
            print(f"[{i}/{len(video_ids)}] DOWNLOAD {vid} → {url}")
            try:
                ret = ydl.download([url])
                if ret == 0:
                    num_downloaded += 1
                else:
                    num_failed += 1
                    print(f"  -> yt-dlp returned non-zero code for {vid}")
            except Exception as e:
                num_failed += 1
                print(f"  -> ERROR downloading {vid}: {e}")

    print("\nSummary:")
    print(f"  Existing   : {num_existing}")
    print(f"  Downloaded : {num_downloaded}")
    print(f"  Failed     : {num_failed}")
    print(f"  Output dir : {video_dir}")
    
    # --- Transcription Section ---
    print("\nStarting audio transcription...")
    
    asr_dir = video_dir / "asr_json"
    asr_dir.mkdir(exist_ok=True)
    
    # Load model once
    try:
        print("Loading Whisper model (medium)...")
        model = whisper.load_model("medium").to("cuda")
        print("Model loaded.")
        
        exts = {".mp4", ".webm", ".mkv"}
        video_files = [v for v in sorted(video_dir.iterdir()) if v.suffix.lower() in exts]
        
        print(f"Found {len(video_files)} videos to check for transcription.")
        
        for vid in video_files:
            asr_path = asr_dir / (vid.stem + ".json")
            transcribe_video(vid, asr_path, model)
            
    except Exception as e:
        print(f"Failed to initialize Whisper or run transcription: {e}")
        
    print("\nTranscription process finished.")
