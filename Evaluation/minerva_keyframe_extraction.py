import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

from google import genai
from google.genai import types
from tqdm import tqdm

api_key = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

MODEL_ID = "gemini-2.0-flash"


def extract_timestamps_gemini(question: str, reasoning: str) -> List[float]:
    """
    Uses Gemini 2.0 Flash to extract relevant timestamps from a reasoning trace.
    Returns a list of timestamps in seconds.
    """
    if not reasoning:
        return []

    prompt = f"""You are a helpful assistant that identifies relevant video timestamps from a reasoning trace and the associated question.
The reasoning trace refers to specific moments or segments in a video. The reasoning trace is the ground truth reasoning trace to answer the question.
Output the specific timestamps you think are relevant to answer the question.
So your task is to:
1. Identify all explicit timestamps mentioned (e.g., "00:15", "1m 30s", "12s").
2. Infer additional relevant timestamps based on context and the question. Think about which moments are crucial to answer the question.
   - E.g., if it says "after 01:30", include timestamps like 90s, 92s, 95s to cover the subsequent event.
   - E.g., if the reasoning mentions "I watched the video from 02:45 to 02:50" then include the relevant timestamps in that range (like 02:46, 02:47, etc.).
   
Return ONLY a JSON list of collected timestamps (in the form MM:SS, and potentially HH:MM:SS). The frames will then be used for an AI reasoning system so the reasoning system needs enough frames to answer the question.

Question:

{question}

Reasoning:

{reasoning}

JSON Output:"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                )
            )
            
            # The response should be a JSON string like "[10.5, 20.0]"
            timestamps = json.loads(response.text)
            
            if isinstance(timestamps, list):
                parsed_timestamps = []
                for t in timestamps:
                    try:
                        if isinstance(t, (int, float)):
                            parsed_timestamps.append(float(t))
                            continue
                        
                        t_str = str(t).strip().lower().replace('s', '')
                        parts = t_str.split(':')
                        
                        val = 0.0
                        if len(parts) == 1:
                            val = float(parts[0])
                        elif len(parts) == 2:
                            val = float(parts[0]) * 60 + float(parts[1])
                        elif len(parts) == 3:
                            val = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
                        
                        parsed_timestamps.append(val)
                    except (ValueError, IndexError):
                        pass

                return sorted(list(set(parsed_timestamps)))
            else:
                print(f"Unexpected JSON format: {timestamps}")
                return []
                
        except Exception as e:
            print(f"Error on attempt {attempt + 1}: {e}")
            time.sleep(2 * (attempt + 1))
    
    return []


def process_dataset(minerva_folder: Path, output_file: Path) -> None:
    dataset_path = minerva_folder / "minerva.json"
    if not dataset_path.exists():
        raise FileNotFoundError(f"{dataset_path} does not exist.")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results: Dict[str, List[float]] = {}
    
    # Check if output file exists to resume or skip
    if output_file.exists():
        with open(output_file, "r", encoding="utf-8") as f:
            try:
                results = json.load(f)
                print(f"Loaded {len(results)} existing extraction results.")
            except json.JSONDecodeError:
                print("Output file exists but is invalid. Starting fresh.")

    print(f"Processing {len(data)} samples...")

    for sample in tqdm(data):
        sample_key = sample.get("key")
        if not sample_key:
            continue
                
        # Skip if already processed
        if sample_key in results:
            continue

        reasoning = sample.get("reasoning", "")
        question = sample.get("question", "")
        timestamps = extract_timestamps_gemini(question, reasoning)
            
        results[sample_key] = timestamps
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Extract timestamps from Minerva reasoning traces using Gemini.")
    parser.add_argument("--minerva_folder", type=str, required=True, help="Path to Minerva dataset folder.")
    
    args = parser.parse_args()
    
    minerva_folder = Path(args.minerva_folder)
    output_file = minerva_folder / "extracted_timestamps.json"
    
    process_dataset(minerva_folder, output_file)

if __name__ == "__main__":
    main()
    
