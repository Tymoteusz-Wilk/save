import argparse
from pathlib import Path
import cv2
import numpy as np
import random
import json
from itertools import permutations

QUESTION = (
    "The square repeatedly cycles through four colors. "
    "Starting with red, what is the color sequence?"
)

SQUARE_COLORS = {
    (0, 0, 255): "red",
    (0, 255, 0): "green",
    (255, 0, 0): "blue",
    (0, 255, 255): "yellow",
}

def generate_video(
    output_path,
    square_colors,
    event_duration_s,
    video_duration_s=5.0,
    fps=30,
    resolution=(256, 256),
    object_size=30,
):
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = resolution
    cx, cy = width // 2, height // 2

    total_frames = round(video_duration_s * fps)

    num_cycle = round(event_duration_s * fps)

    if num_cycle < 4:
        raise ValueError("movement_duration_s is too short.")

    if num_cycle > total_frames:
        raise ValueError(
            f"Movement duration {event_duration_s}s is too long "
            f"for a {video_duration_s}s video."
        )
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height),
    )

    r = object_size // 2

    cycle_start_offset = random.randrange(num_cycle)

    for n in range(total_frames):
        frame = np.full(
            (height, width, 3),
            255,
            dtype=np.uint8,
        )
        cycle_offset = (n + cycle_start_offset) % num_cycle
        color_index = len(square_colors) * cycle_offset // num_cycle 
        square_color = square_colors[color_index]

        # Black square
        cv2.rectangle(
            frame,
            (cx - r, cy - r),
            (cx + r, cy + r),
            square_color,
            thickness=-1,
        )

        writer.write(frame)

    writer.release()

    return {
        "video": str(output_path),
        "event_duration_s": event_duration_s,
        "fps": fps,
        "num_frames": total_frames,
        "duration_s": total_frames / fps
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the synthetic periodic-color video dataset.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory for videos and dataset.json")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    video_id = 0
    dataset_json = []
    video_dir = output_dir / "Videos"

    red = (0, 0, 255)
    remaining_colors = [color for color in SQUARE_COLORS if color != red]
    video_sequences = [
      (red, *remaining_sequence)
      for remaining_sequence in permutations(remaining_colors)
    ]

    for video_duration in [600.0, 120.0, 60.0, 30.0]:
        for _ in range(4):
            for square_colors in video_sequences:
                for event_duration in [2.0, 5.0, 10.0, 15.0]:
                    video_file = video_dir / f"{video_id}.mp4"
                    generate_video(
                        video_file,
                        square_colors,
                        event_duration_s=event_duration,
                        video_duration_s=video_duration
                    )
                    answer_choices = random.sample(
                        [
                            sequence
                            for sequence in video_sequences
                            if sequence != square_colors
                        ],
                        k=4
                    )
                    answer_choices.append(square_colors)
                    random.shuffle(answer_choices)
                    answer_id = answer_choices.index(square_colors)
                    formatted_answer_choices = [
                        " → ".join(
                            SQUARE_COLORS[color].title()
                            for color in sequence
                        )
                        for sequence in answer_choices
                    ]


                    dataset_json.append({
                        "key": f"{video_id}",
                        "video_id": f"{video_id}",
                        **{
                            f"answer_choice_{index}": choice
                            for index, choice in enumerate(formatted_answer_choices)
                        },
                        "answer_id": answer_id,
                        "movement_duration": event_duration,
                        "question": QUESTION,
                        "video_duration": video_duration
                    })
                    video_id += 1

    dataset_file = output_dir / "dataset.json"
    with dataset_file.open("w", encoding="utf-8") as file:
        json.dump(dataset_json, file, indent=2, ensure_ascii=False)
        
