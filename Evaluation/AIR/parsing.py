import json
import re
from typing import Any, List, Optional, cast


_JSON_CODE_FENCE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    flags=re.IGNORECASE | re.DOTALL,
)


def _remove_json_trailing_commas(json_text: str) -> str:
    """Remove commas before `}` or `]`, but never commas inside JSON strings."""
    output: List[str] = []
    in_string = False
    escaped = False
    length = len(json_text)

    for index, character in enumerate(json_text):
        if in_string:
            output.append(character)
            if escaped:
                escaped = False
            elif ord(character) == 92:
                escaped = True
            elif character == "\"":
                in_string = False
            continue

        if character == "\"":
            in_string = True
            output.append(character)
            continue

        if character == ",":
            next_index = index + 1
            while next_index < length and json_text[next_index].isspace():
                next_index += 1
            if next_index < length and json_text[next_index] in "}]":
                continue

        output.append(character)

    return "".join(output)


def _parse_integer_field(value: Any, field_name: str) -> int:
    """Parse an integer without silently truncating fractional or boolean values."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, got boolean {value!r}")

    if isinstance(value, int):
        return value

    if isinstance(value, float) and value.is_integer():
        return int(value)

    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value)

    raise ValueError(f"{field_name} must be an integer, got {value!r}")


def parse_frame_analysis_json(response_text: str, num_batch_frames: int) -> List[int]:
    print(response_text)

    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Frame-analysis response is empty")

    json_text = response_text.strip().lstrip("\ufeff")
    fenced_match = _JSON_CODE_FENCE.fullmatch(json_text)
    if fenced_match:
        json_text = fenced_match.group(1).strip()

    try:
        parsed_response = json.loads(json_text)
    except json.JSONDecodeError as strict_error:
        repaired_json_text = _remove_json_trailing_commas(json_text)
        if repaired_json_text == json_text:
            raise ValueError(
                f"Frame-analysis response is not valid JSON: {strict_error.msg}"
            ) from strict_error

        try:
            parsed_response = json.loads(repaired_json_text)
        except json.JSONDecodeError as repaired_error:
            raise ValueError(
                f"Frame-analysis response is not valid JSON: {repaired_error.msg}"
            ) from repaired_error

    if not isinstance(parsed_response, list):
        raise ValueError("Frame-analysis response must be a JSON array")

    batch_scores: List[Optional[int]] = [None] * num_batch_frames

    for position, item in enumerate(parsed_response, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Frame-analysis item {position} must be a JSON object")
        if "Index" not in item or "Score" not in item:
            raise ValueError(f"Frame-analysis item {position} must contain Index and Score")

        frame_index = _parse_integer_field(item["Index"], "Index")
        score = _parse_integer_field(item["Score"], "Score")

        if not 0 <= frame_index < num_batch_frames:
            raise ValueError(f"Invalid frame index: {frame_index}")

        if not 1 <= score <= 5:
            raise ValueError(f"Invalid relevance score: {score}")

        if batch_scores[frame_index] is not None:
            raise ValueError(f"Duplicate frame index: {frame_index}")

        batch_scores[frame_index] = score

    missing = [i for i, score in enumerate(batch_scores) if score is None]
    if missing:
        raise ValueError(f"Missing scores for frames: {missing}")

    return cast(List[int], batch_scores)
