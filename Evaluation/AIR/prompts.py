ANALYSIS_PROMPT_TEMPLATE = """You are an expert visual reasoner. Step by step analyze how well the provided images match the following query (with options):
Query: {query}

Rate the relevance from 1 to 5, using these exact definitions:
1 – Not relevant at all: no relation between image content and the query.
2 – Slightly relevant: only minor contextual hints, but not central to answering.
3 – Moderately relevant: contains preparatory or follow-up context (e.g. setup actions) related to the query.
4 – Highly relevant: shows clear evidence to support query but still has ambiguity or missing detail.
5 – Perfectly matches: fully sufficient and unambiguous evidence to answer the query.

Avoid overthinking. Trust your immediate judgment.
Examples:
– Image of an empty room (no people or objects) → Reasoning: There is nothing related to the query. Score: 1
– Image showing exactly the queried action (clear, direct match) → Reasoning: It perfectly depicts the required event. Score: 5

Respond with exactly one valid JSON array and nothing else.

Requirements:
- Return exactly one object for every provided frame.
- Use the exact zero-based Index shown in each frame header. In this case indices go from {start} to {end}, both inclusive.
- Score must be an integer from 1 through 5.
- Do not include text before or after the JSON array.

Example:
[
    {{
        "Index": 0,
        "Score": 4,
        "Reasoning": "The frame clearly shows evidence relevant to the question."
    }}
]
"""

FINAL_ANSWER_PROMPT_TEMPLATE = """Select the best answer to the question based on the video. Respond with correct option (digit) if multiple options are given or with numeric answer if the question does not provide any options.
Question: {query}

Always output your answer in the format:
Final Answer: <option or numeric answer>

DO NOT output anything else.
"""
