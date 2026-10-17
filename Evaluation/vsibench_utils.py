import re
from typing import Dict, List, Optional


def format_vsibench_question(question: str, sample: dict) -> str:
    """Format a VSIBench question for model input.

    MCA tasks: digit-indexed choices (compatible with existing extract_answer).
    NA tasks:  prompt for a single numeric answer.
    """
    if sample.get("is_na_task", False):
        return (
            f"{question}\n\n"
            "This question requires a numerical answer."
        )

    answer_choices = [
        sample[f"answer_choice_{i}"]
        for i in range(4)
        if sample.get(f"answer_choice_{i}")
    ]
    choices_text = "".join(f"({i}) {choice}\n" for i, choice in enumerate(answer_choices))
    return f"{question}\n\nAnswer choices:\n{choices_text}"


def extract_na_answer(response: str) -> Optional[float]:
    """Extract a numeric answer from model response for NA tasks.

    Tries (in order):
    1. "Final Answer: (42.5)"  or  "Final Answer: 42.5"
    2. First standalone number in the text.
    """
    # Pattern 1: explicit Final Answer marker (with or without parentheses)
    m = re.search(r'[Ff]inal\s+[Aa]nswer\s*:\s*\(?(-?\d+(?:\.\d+)?)\)?', response)
    if m:
        return float(m.group(1))

    # Pattern 2: first number that looks like a measurement (possibly decimal)
    m = re.search(r'\b(-?\d+(?:\.\d+)?)\b', response)
    if m:
        return float(m.group(1))

    return None


def compute_mra(predicted: float, ground_truth: float) -> float:
    """Compute Mean Relative Accuracy for a single prediction.

    Averages binary accuracy across 10 thresholds r in {0.5, 0.55, ..., 0.95}:
        score += 1  if  |predicted - ground_truth| / ground_truth <= 1 - r
    Returns a value in [0, 1].
    """

    thresholds = [0.5 + x / 20 for x in range(10)]

    mra = 0

    for threshold in thresholds:
        if abs(predicted - ground_truth) / ground_truth <= 1 - threshold:
            mra += 1

    return mra / 10


_DIR_SUBTYPES = {
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
}


def vsibench_metrics_fn(results: List[Dict]) -> Dict:
    """Compute VSIBench metrics per question type, then average across types.

    The three object_rel_direction subtypes (easy/medium/hard) are merged into
    a single 'object_rel_direction' score by averaging their per-type means.
    Error entries are excluded. The 'correct' field holds the per-sample score
    (exact-match for MCA, MRA for NA).
    """
    valid = [r for r in results if "error" not in r]

    # Group scores by question_type
    by_type: Dict[str, List[float]] = {}
    for r in valid:
        qt = r.get("question_type", "unknown")
        by_type.setdefault(qt, []).append(float(r.get("correct", 0.0)))

    # Compute per-type mean
    type_scores: Dict[str, float] = {qt: sum(v) / len(v) for qt, v in by_type.items()}

    # Merge the three direction subtypes into one
    dir_parts = [type_scores.pop(qt) for qt in _DIR_SUBTYPES if qt in type_scores]
    if dir_parts:
        type_scores["object_rel_direction"] = sum(dir_parts) / len(dir_parts)

    overall = sum(type_scores.values()) / len(type_scores) if type_scores else 0.0

    output = {"overall": round(overall * 100, 2)}
    for qt, score in sorted(type_scores.items()):
        output[qt] = round(score * 100, 2)
    return output


def create_vsibench_na_prompt(question: str, output_reasoning: bool) -> str:
    """Wrap a pre-formatted VSIBench NA question in a full prompt.

    The question already contains the output format instruction, so we only add
    a spatial-reasoning intro and optionally ask for step-by-step reasoning.
    """
    intro = (
        "You are an expert at spatial reasoning. "
        "Watch the video carefully and answer the following numerical question."
    )

    format_instruction = ('Output your final answer as a number in the format "Final Answer: <number>" '
                        '(e.g., "Final Answer: 42.5").')
    

    reasoning_hint = "\nThink step by step before giving your final answer." if output_reasoning else ""
    return f"{intro}{reasoning_hint}\n\n{question}\n{format_instruction}"


def create_vsibench_mca_prompt(question: str, output_reasoning: bool) -> str:
    """Wrap a pre-formatted VSIBench MCA question (with choices embedded) in a full prompt."""
    intro = (
        "You are an expert at spatial reasoning. "
        "Watch the video carefully and answer the following multiple-choice question."
    )
    format_instruction = (
        'After explaining your reasoning, output the final answer in the format "Answer: (X)" '
        "where X is the digit of your chosen answer choice (e.g., Answer: (0)). "
        "Never say \"unknown\" or \"unsure\" — provide your best guess."
        if output_reasoning else
        'Output ONLY your final answer in the format "Answer: (X)" '
        "where X is the digit of your chosen answer choice (e.g., Answer: (0)). "
        "Do not include any other text."
    )
    return f"{intro}\n\n{question}\n\n{format_instruction}"
