"""
MR. Video: "MapReduce" is the Principle for Long Video Understanding.

Reference: Pang & Wang, arXiv:2504.16082 (Apr 2025)
           https://github.com/ziqipang/MR-Video

Pipeline:
  Stage A — Captioning (question-agnostic, cached):
    Pre-Map: character selection per 2-min super-segment (Table C)
    Map:     scene split (Table A) + dense caption (Table D) per 10s segment
    Reduce:  character merge (Table E) + caption modify (Table F)

  Stage B1 — Analysis I: Question Intention (per question):
    Map:     segment intention per 50-scene chunk (Table G, VLM + frames)
    Reduce:  global intention (Table H, LLM)

  Stage B2 — Analysis II: Goal-Aware (per question):
             query proposal (Table I, LLM)
    Map:     local analysis per relevant segment (VLM, 32 frames)
             global analysis across all segments (VLM, 1 frame/seg)
    Reduce:  answer generation (Table J, LLM)
"""

from __future__ import annotations

import ast
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from decord import VideoReader, cpu
from google import genai
from PIL import Image

from . import config
from ..gemini_utils import generate_with_retry, pil_to_jpeg_part
from ..video_utils import load_transcript_range, load_transcript


# ---------------------------------------------------------------------------
# Prompts — verbatim instruction text from paper Tables A–J,
# output format changed to JSON for robust parsing.
# ---------------------------------------------------------------------------

PROMPT_SCENE_SPLIT = """\
## Context
You will be given a few continuous screenshots of the video corresponding to approximately 10 seconds of video duration, and provide detailed, faithful, and accurate analysis of this video segment. The objective of this analysis is to group the video into short segments based on the contents for the sake of captioning and user question answering.

## Instructions
To perform the analysis of decomposing a video into shorter parts, let's do it step by step.
1. Based on the provided frames of this video segment, please describe the contents of the video segment briefly and accurately. You should cover each action and event in the clip. The description should be detailed, faithful, and accurate.
2. Based on your description, please answer the following question: "Is this video segment a single scene or a combination of multiple scenes?" The definition of a scene is a single, self-contained, and continuous event that could be easily summarized into one sentence by a human.
3. If the answer to the previous question is "no", please provide the index of frame(s) separating the scenes from the given frames. Frame indices start from 0.

Output JSON in the following format:
{"description": "<brief description>", "single": true_or_false, "transition_frames": [<0-indexed frame indices where scene transitions occur; empty list if single scene>]}

Please pay special attention to:
- The precise localization of the frames is very important for downstream tasks.
- The summarization at the scene level should be consistent with the frames you provided. For instance, the number of scenes should be one more than the number of frames in the list. If you provide 0 frames since the images display a consistent scene, you will give 1 summary; if you provide 1 frame, there should be 2 summaries; if you provide 2 frames, there should be 3 summaries, etc.
Now you will be presented the video frames, please perform the analysis carefully.\
"""

PROMPT_SCENE_MERGE = """\
You are going to help with determining if a short video segment is a consistent scene. You will be given a few continuous screenshots of the video clip, and provide detailed, faithful, and accurate analysis of this video segment.
Your objective is simple: if *the video clip starting from the second frame* is a consistent scene with *the first frame*. Answer with "yes" or "no".
Now you will be presented the video frames, please perform the analysis carefully.\
"""

PROMPT_CHAR_SELECT = """\
# 1. Motivation
You are participating in a video captioning task, but you can only watch a few frames of the video and lack a broader context. Therefore, you will use a character-centric and object-centric visual memory that stores the key characters and objects in the video. Your objective is to identify the potential key characters and objects from the video, that could be influential, and organize them into a visual memory for downstream tasks.

# 2. Input and Output
You will be given the following inputs:
## 2.1 Input
You will have several sparsely sampled frames of the current video clip.
## 2.2 Output
Output JSON in the following format:
{{"appeared_characters": ["NAME1", "NAME2", ...], "character_details": [{{"name": "<NAME>", "description": "<how to identify this character>", "frame": <0-indexed frame index>}}, ...]}}

Guidelines:
1. NAME should be a general name, such as person_a, person_b, person_c, object_a, etc. Try to be rigorous and faithful to the video without making assumptions.
2. "description" should be a short description of the character's and object's appearance and properties, especially how to uniquely identify the character or object from the representation frame.
3. "frame" must be an integer representing the 0-indexed position of the frame in the sequence you were shown (i.e. the first frame is 0, the second is 1, etc.). Do NOT output a timestamp or time value — output the integer index only. Choose the frame that best represents the character or object, favorably the most salient frame showing the front face of the character.

## 2.3 Example Output:
{{"appeared_characters": ["person_b", "person_c", "dog_a"], "character_details": [{{"name": "person_b", "description": "a man with short hair and glasses", "frame": 10}}, {{"name": "person_c", "description": "a woman with long hair and a blue dress", "frame": 20}}, {{"name": "dog_a", "description": "a dog standing beside the man with short hair", "frame": 10}}]}}

# 3. Guidelines
This is not an easy task, please make sure to use your advanced reasoning ability and check every item and step carefully. The following guidelines are very important for you to finish this task:
1. Please imagine yourself as a human watching the video, trying to perceive the salient things from the video and understanding the deeper plots of the video.
2. When you are selecting the characters for the visual memory, please be picky:
(a) Only select the characters and objects that you believe are salient and could significantly influence the plot. It could be a person in the movie, an animal in the documentary or cartoon, etc. Make your best judgements.
(b) Only include a character if it is displayed saliently with great emphasis. Be conservative if you cannot identify the character clearly. Better to be safe than sorry.
3. Format is very important. Please strictly follow the JSON format above to ensure smooth post-processing.
4. Please make sure that "appeared_characters" and "character_details" are consistent.

# 4. Your Job
Now your job begins.\
"""

PROMPT_DENSE_CAPTION = """\
# 1. Instructions
You will be given a few continuous screenshots of a video clip, some potential key characters and objects of the video in your memory, and the caption of the previous scene. Your objective is to generate a caption for current displayed scene. Your analysis will be faithful and accurate to the video.
Input:
1. Visual Memory: the names, representative video frames, and the identifiable properties of the characters and objects in the visual memory.
2. Previous Caption: the caption of the previous scene.
3. Video Frames: the few continuous screenshots of the current video clip.

# 2. Guidelines
When generating the caption, please follow the guidelines below and solve this problem step by step:
1. First, describe the main content of the current scene briefly.
2. Second, use the visual memory to identify if any characters or objects from the visual memory appear in the current scene. If so, please list their name out.
3. Third, describe the scene in detail, including the characters, their actions, the objects, the properties of the characters and objects, the environment, and other types of contents, etc.
Some more detailed tips:
1. When generating the captions, please take the previous scene as contexts and pretend that you are watching a video continuously. The goal is that a human should read your captions and feel like watching a continuous video.
2. When generating the captions, please be faithful to the video and make logical connections between the scenes.
3. When you encounter characters, please utilize the information and name from the visual memory if what you see matches the visual memory. For instance, if the visual memory contains a character named "person_a", you should use <person_a> to refer to the character in your captions. ALWAYS use the notation for angle brackets for characters/objects.
Important Rules:
1. The quality of this step is very very very important.
2. I want you to be very detailed and faithful to the video. At least, you should go over the following aspects:
2.1 What are the characters, what are their appearances, what are there clothes, what are their actions, what are their emotions?
2.2 What are the objects, what are their properties, what are their relationships with the characters?
2.3 What are the environments, what are the background, what are the weather, what are the time of the day?
2.4 Are there any text on the screen? What are they?
2.5 If there is anything salient or anything weird, please describe it.

# 3. Format
Output JSON in the following format:
{{"brief_description": "<brief summary of the scene>", "appeared_characters": ["NAME1", "NAME2", ...], "detailed_description": "<detailed description of the scene>"}}

For characters ALWAYS use the angle bracket notation.
Your output MUST be of valid JSON format.

# 4. Your Job
Now your job begins.

Visual Memory:
{visual_memory}

Previous Caption:
{prev_caption}\
"""

PROMPT_CHAR_MERGE = """\
# 1. Instructions
You will be given two sets of frames captured from a video, describing several characters or objects from the video.
Your objective is to find if any character or object appears in both sets. If so, please help me locate the character or object and find the better frame representing the characters and objects.
Input:
1. Set 1: the names, representative video frames, and the identifiable properties of the characters and objects.
2. Set 2: the names, representative video frames, and the identifiable properties of the characters and objects.

# 2. Guidelines and Tips
This is not an easy task, please make sure to use your advanced reasoning ability and check every item and step carefully. The following guidelines are very important for you to finish this task:
1. Please work on this problem via two steps: (a) check if any items from the first set is repeated with the second set; (b) if so, find the better frame representing the character or object.
2. Please rely on both the video frame information and the identifiable properties to carefully understand the characters and objects.
3. When you are selecting the better frame for an object, please consider the following factors: (a) the frame should be the most salient frame showing the front face of the character; (b) the frame should be the most representative frame showing the character or object.
4. Sometimes the characters or objects are captured from different angles or distances, please make your best judgement to check if they are the same character or object.

# 3. Output Format
Please strictly follow the format below to ensure smooth post-processing. Output JSON in the following format:
{"repeated": [[<Character_name_in_Set_1>, <Character_name_in_Set_2>], ...]}
An example output should be: {"repeated": [["person_a", "person_b"], ["dog_a", "dog_b"]]}
If no characters are repeated across the two sets, return: {"repeated": []}

# 4. Your Job
Now you will receive two sets of frames and their character descriptions. Please start your responses with the information provided.

Set 1 Characters:
{set1_chars}

Set 2 Characters:
{set2_chars}\
"""

PROMPT_CAPTION_MODIFY = """\
# 1. Instructions
You will be given a description of a video clip, which potentially contains some characters. After some analysis, I have decided to change the name of the characters or objects, and your job is to help me modify the descriptions to the new names.
Input:
1. Old Description: the old description of the video clip, containing the fields of Brief Description, Appeared Characters, and Detailed Description.
2. Modified List: a list of characters to be modified in the format of OLD_NAME -> NEW_NAME.
Output:
Your output should be the modified description of the video clip strictly following the original format and contents, only with names changed.
In particular please keep the JSON format of the input, your output MUST also be a valid JSON.

# 2. Guidelines
1. Only change the names, do not change the format or any contents.
2. Please remember to update all the Brief Description, Appeared Characters, and Detailed Description.
3. Keep the names consistent.
4. The format of the characters in Brief and Detailed Description is <NAME>, please follow the same format.

# 3. Your Job
Now your job begins.

Old Description:
{old_description}

Modified List:
{modified_list}\
"""

PROMPT_SEGMENT_INTENTION = """\
# 1. Motivation
You will conduct the first step of long video understanding: **perceiving short video segments** and **analyze their relevance to the user's question**. By using short-segment analysis, you can avoid the limitation of the model's context length for long videos.
You will have access to the following information for the current video segment:
1. A question.
2. The frames sampled from the video, each corresponding to a scene in the captions.
3. The captions of the video generated by a video captioning model, decomposed into short scenes representing different video actions. Notably, we have marked the potentially key characters or objects using the format of <NAME>. However, it is not entirely reliable (e.g., missing characters or inconsistent tracking across frames), please use it with reasoning.

# 2. Output Formats
Output JSON in the following format:
{{"reasoning": "<Your reasoning process. Please be precise, concise, and clear. Mentioning evidence if any.>", "relevant_segments": [[t_start, t_end], ...], "confidence_level": <integer 1-5>, "key_characters": ["<character synonym in question, identifiable properties or NAME in captions>"]}}
Your output MUST be a valid JSON.

Where:
- "reasoning": your reasoning process
- "relevant_segments": the time range of the video segments that are relevant to the question. Please strictly follow the time information from the captions. If you think a continuous period is necessary for the question, merge them into a single segment. Return an empty list if none of the segments are relevant.
- "confidence_level": your confidence level (1=almost guessing, 5=almost certain)
- "key_characters": the key characters mentioned in the question and how to identify them. Keep the list empty if the question is not related to any characters.

# 3. Instructions and Guidelines
## Information Reliability
The principle is to **combine the information from the captions, video frames, and the question (including the options, if any)** to analyze the user's intention. The reliability of the information is:
1. The question: raised by the user, the most important and reliable.
2. Video frames: reliable, but only covers a small portion of the video.
3. Captions: less reliable, but covering more details, especially the "NAME" representing character/object names. You should combine the information from the question and video frames when using the captions.

## Analysis Tips
1. Think carefully about how a short video segment could contribute to long video understanding by paying attention to the question and video segment contents. Some examples are:
- For question on visual details, you should check if the video segment **contains the scene that the user wants**.
- For question on information over a period of time, such as the order or the number of actions, you should reason **whether this segment can contribute part of the analysis**.
- For question on the reason or implication of the story/actions in the video, you should check if the video segment **contains the key information** that can help you understand the story/actions.
2. Finding the key video segment is critical. If the user mentions a clear criteria, such as specific character of object, try to use it **precisely** and **rigorously** in your analysis.
3. If the question asks for certain characters in the plot/story, you should potentially localize its NAME in the captions, or clearly specify its appearance properties.
4. Pay attention to the information reliability mentioned above.
5. Imagine yourself watching a video using the sampled frames and the captions.
6. When discussing your analysis, please provide the reasoning process and your confidence level between 1 (almost guessing, no clear evidence of being relevant to the question) to 5 (almost certain, clear evidence of being relevant to the question).
7. If the answer should be answered with contexts, for "relevant_segments", you should include one more scene before and after the most possible scene to increase robustness. For example, if the most possible segment is (10, 20), and its previous and next scenes are (5, 10) and (20, 25), then you should make it (5, 25) so that the contents between two scenes won't be missed.

## Your Input
1. The question: a question coming with options.
2. The frames: a list of frames sampled from the video (1 frame per scene).
3. The captions: a list of captions decomposed into short scenes. Each caption is the format of "(t_start, t_end): caption". Time is represented in seconds.

# 4. Your Job Starts

Question: {question}

Captions:
{captions}\
"""

PROMPT_GLOBAL_INTENTION = """\
# 1. Motivation
You will conduct **user intention analysis** as a step of long video understanding: what is the question asking about. The questions from the users might be vague or not self-contained. You will complete the question by finding the relevant video segments, characters/objects, or how the short video segments contribute to the long video understanding.
You will have access to the following information:
1. A question.
2. Your analysis of short video segments: is the video segment relevant to the question?

# 2. Instructions and Guidelines
## Objectives
Your goal is to merge the information from separate short video segments into a complete understanding at the video level. Your most critical output for the downstream parts are the "relevant_segments" and "key_characters". Notably, you will carefully use your reasoning skills to handle the following issues:
1. Segment-level analysis might guess some relevant segments or characters for the question. You should select the most relevant segments and characters based on a video-level understanding, and ignore the less relevant ones.
2. Segment-level analysis might contain contradicting information since they come from separate analyses. You should carefully merge the information from different segments, and provide reliable information for the downstream analyses steps.
3. You should clarify how the results from segment-level can contribute to the long video understanding. For example, do we want to "sum", "merge", or "select" the information from individual segments?

## Output Formats
Output JSON in the following format:
{{"reasoning": "<Your reasoning process. Please be precise, concise, and clear. Mentioning evidence if any.>", "relevant_segments": [[t_start, t_end], ...], "key_characters": ["<character synonym in question, identifiable properties or NAME in captions>"], "local_or_global": true_or_false}}

Where:
- "relevant_segments": list the time range of the video segments that are relevant to the question. Merge the scenes if you think a continuous period is necessary for the question.
- "key_characters": the key characters that are mentioned in the question and how to identify them. Keep the list empty if the question is not related to any characters.
- "local_or_global": true if the question requires combining contexts from different segments (global question), false if a single segment suffices (local question).

## Principles and Tips
1. Think carefully about how a short video segment could contribute to long video understanding.
2. Finding the key video segment is critical. If the user mentions a clear criteria, try to use it **precisely** and **rigorously** in your analysis.
3. Imagine yourself watching a video using the sampled frames. Figuring out the flow of the plots is critical.
4. If the question is not really about the **whole video**, do not specify more than 10 relevant segments.
5. You should propose **at least 1 relevant segment**. If you don't think any segment is relevant, return a most likely segment and say "I have low confidence on the relevance of the segments".

# 3. Your Job Starts

Question: {question}

Segment Analyses:
{segment_analyses}\
"""

PROMPT_QUERY_PROPOSAL = """\
# 1. Motivation
In this step of long video understanding, you are making preparations for calling vision-language models to analyze sampled video frames. Based on the user's question and a video-level analysis from yourself, you will **propose questions to prompt the vision-language models** to analyze the video frames.
You will access the following information:
1. A question.
2. A video-level analysis containing: Reasoning, Relevant Segments, Key Characters, and whether the question is Local or Global.

# 2. Instructions and Guidelines
## Objectives
When thinking about the questions to ask, please pay attention to how the next step will sample the video frames:
1. Local: Sample 32 video frames for each relevant segment. The vision-language models can use your question to check the details of each segment.
2. Global: Sample 1 video frame for each segment, sequentially. The vision-language models can use your question to check the flow of the plots or conduct reasoning over a longer period of time.
Therefore, you should propose two questions:
1. A local question: what kind of detailed information or evidence should the vision-language models find in each segment?
2. A global question: what kind of reasoning should the vision-language models conduct on a longer time span?

## Output Formats
Output JSON in the following format:
{{"reasoning": "<Your reasoning process. Please be precise, concise, and clear. Explicitly thinking about what kind of information is missing or important for the question.>", "local_question": "<Your question for the local analysis.>", "global_question": "<Your question for the global analysis.>"}}
Please strictly follow this format, you MUST output a valid JSON.

## Principles and Tips
1. Think carefully about how a short video segment could contribute to long video understanding.
2. Keep your question concise, clear, and within a few sentences. Do not enumerate or explicitly depend on any time information.
3. Remember to use the options from the original questions, expressed with (A), (B), (C), (D), to think about the best way to distinguish the correct one. Include the original options as context for the vision-language models.
4. Your output questions should only contain a question and options. Do not include any analyses, speculations, or reasoning into the question. For example, the question should directly start as "Describe ... (A) ..., (B) ..., (C) ..., (D) ...", "What is ... (A) ..., (B) ..., (C) ..., (D) ..., (E) ..." or similar formats.

# 3. Your Job Starts

Question: {question}

Video-level Analysis:
{global_intention}\
"""

PROMPT_ANSWER_GENERATION = """\
# 1. Motivation
You are at the last step of long video understanding. You will have the user's question and a series of your analysis to finally answer the user's question.
Before conducting actual analysis, it is important to understand the steps of the previous analysis that will be presented to you:
1. Video-level User Intention Analysis: You first analyze which parts of the video and what kind of characters are relevant to the user's question. You also think about how each video segment could contribute to the long video understanding.
2. Goal Proposal: To call vision-language models to analyze the video segments, you have proposed two questions for the VLMs to use. The first question is called "local question", used for detailed analysis for each segment, and the second question is called "global question", used for joint analysis and reasoning across multiple segments.
3. Goal-aware Analysis: You will receive the results of the vision-language models' perception for each video segment using the local question and across multiple segments using the global question. You should evaluate the quality of the information provided to you, especially which parts are reliable and informative for answering the user's question.

# 2. Instructions and Guidelines
1. Think carefully about how a short video segment could contribute to long video understanding by paying attention to the question and video segment contents.
2. Carefully consider whether the analysis at local segments or across multiple segments is more important for answering the user's question.
3. With the information provided to you, imagine yourself as a human watching the video. Figuring out the flow of the plots is critical.
4. It is possible that some information is vague or contradicting each other. You should utilize advanced reasoning skills to resolve the contradictions. Some very useful principles are:
- If the user has mentioned a specific criteria, try to use it **precisely** and **rigorously** in your analysis.
- Try to utilize the confidence levels provided in the answers.
- Think about whether the analysis at local segments or across multiple segments could contribute to the long video understanding.
- Humans have a limited memory. Always prioritize the most salient information.
5. Pay attention to the time information. They might provide additional correspondence information across different segments and analyses.

# 3. Output Format
Output JSON in the following format:
{{"reasoning": "<Your advanced reasoning based on the information above.>", "answer": <For multiple choice questions: An integer from 0 to 4 indicating the correct option. If you cannot find a correct answer, make a guess. Output the integer only, no letters or extra characters. For numeric questions: Output your answer as a float/int.>}}

# 4. Your Job Starts
------------------------------

Question: {question}

Video-level User Intention Analysis:
{global_intention}

Goal Proposal (Local and Global Questions):
{proposals}

Goal-aware Local Analysis (per relevant segment):
{local_analyses}

Goal-aware Global Analysis:
{global_analysis}\
"""


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

def _parse_json_response(text: str) -> dict:
    """Robustly parse a JSON object from LLM output."""
    # Brace-matching scan
    candidate = None
    for match in re.finditer(r"\{", text):
        start = match.start()
        depth = 0
        for i, ch in enumerate(text[start:]):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start: start + i + 1]
                    break

        if candidate:
            break


    if candidate:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        # LLMs sometimes emit \' inside double-quoted strings, which is invalid JSON.
        # Strip the backslash and retry.
        try:
            parsed = json.loads(candidate.replace("\\'", "'"))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        try:
            parsed = ast.literal_eval(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    raise ValueError(f"Could not parse JSON dict from response: {text!r}")


def _extract_answer(value):
    """Extract the answer from the parsed JSON "answer" field.

    The prompt asks for an int (0-4) for MCA or a float/int for NA tasks,
    so the value is already the correct type when JSON parsing succeeds.
    Falls back to regex on the stringified value if it's a plain string.
    """
    if isinstance(value, float) or isinstance(value, int):
        return value
    
    # "answer" key was missing or had an unexpected string value — treat as failure
    return -1


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class MRVideo:
    """
    MR. Video agent for long-form video QA.

    Instantiate once per video; call run(question) for each question.
    The Captioning stage (Stage A) is question-agnostic and cached to disk.
    """

    def __init__(self, video_path: Path, asr_dir: Path):
        self.video_path = Path(video_path)
        self.asr_dir = asr_dir
        self.video_id = self.video_path.stem

        try:
            self.vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        except Exception as exc:
            raise ValueError(f"Cannot open video: {video_path}") from exc

        self.total_frames = len(self.vr)
        self.video_fps = float(self.vr.get_avg_fps())
        if self.video_fps <= 0:
            raise ValueError(f"Invalid FPS ({self.video_fps}) for {video_path}")
        self.duration = self.total_frames / self.video_fps

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        self.client = genai.Client(api_key=api_key)

        # Cache directory
        self._cache_dir = self.video_path.parent.parent / "mrvideo_cache" / self.video_id
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        # Token tracking — split by phase
        self._pre_in_tok:    List[int] = []   # Captioning (VLM)
        self._pre_out_tok:   List[int] = []
        self._pre_th_tok:    List[int] = []
        self._agent_in_tok:  List[int] = []   # Analysis (LLM + VLM)
        self._agent_out_tok: List[int] = []
        self._agent_th_tok:  List[int] = []

    # ------------------------------------------------------------------
    # Token tracking
    # ------------------------------------------------------------------

    def _track(self, usage, preprocessing: bool = False) -> None:
        print(usage)
        if usage:
            if preprocessing:
                self._pre_in_tok.append(usage.prompt_token_count or 0)
                self._pre_out_tok.append(usage.candidates_token_count or 0)
                self._pre_th_tok.append(getattr(usage, "thoughts_token_count", None) or 0)
            else:
                self._agent_in_tok.append(usage.prompt_token_count or 0)
                self._agent_out_tok.append(usage.candidates_token_count or 0)
                self._agent_th_tok.append(getattr(usage, "thoughts_token_count", None) or 0)

    # ------------------------------------------------------------------
    # Frame extraction
    # ------------------------------------------------------------------

    def _extract_frames(self, start_sec: float, end_sec: float, n_frames: int) -> Tuple[List[Image.Image], List[float]]:
        """Extract exactly n_frames uniformly from [start_sec, end_sec]."""
        start_sec = max(0.0, start_sec)
        end_sec   = min(end_sec, self.duration)
        if start_sec >= end_sec or n_frames <= 0:
            return [], []

        if n_frames == 1:
            timestamps = [(start_sec + end_sec) / 2]
        else:
            step = (end_sec - start_sec) / (n_frames - 1)
            timestamps = [start_sec + i * step for i in range(n_frames)]

        frames = []
        for ts in timestamps:
            frame_idx = int(round(ts * self.video_fps))
            frame_idx = max(0, min(frame_idx, self.total_frames - 1))
            try:
                frames.append(Image.fromarray(self.vr[frame_idx].asnumpy()).convert("RGB"))
            except Exception:
                pass

        return frames, timestamps
    
    def _extract_frame_at_timestamp(self, ts: float) -> Image.Image:
        frame_idx = int(round(ts * self.video_fps))
        frame_idx = max(0, min(frame_idx, self.total_frames - 1))
        
        return Image.fromarray(self.vr[frame_idx].asnumpy()).convert("RGB")

    # ------------------------------------------------------------------
    # Transcript
    # ------------------------------------------------------------------

    def _transcript_for(self, start_sec: float, end_sec: float) -> str:
        return load_transcript_range(self.asr_dir, self.video_id, (start_sec, end_sec))

    def _transcript_for_timestamp(self, ts: float) -> str:
        return load_transcript(self.asr_dir, self.video_id, [ts], include_timestamps=False)

    # ------------------------------------------------------------------
    # API call helpers
    # ------------------------------------------------------------------

    def _call_raw(self, content: list, preprocessing: bool) -> str:
        model = config.PREPROCESSING_MODEL if preprocessing else config.ANALYSIS_MODEL
        resp = generate_with_retry(self.client, model, content, temperature=config.TEMPERATURE)
        self._track(getattr(resp, "usage_metadata", None), preprocessing=preprocessing)
        return resp.text or ""

    def _call(self, prompt_text: str, frames: List[Image.Image], timestamps: Optional[List[float]], preprocessing: bool) -> str:
        content = [prompt_text] 
        
        if not timestamps:
            content += [
                pil_to_jpeg_part(f, max_width=config.FRAME_MAX_DIM, quality=config.JPEG_QUALITY)
                for f in frames
            ]
        else:
            for f, ts in zip(frames, timestamps):
                content.append(f"Frame at timestamp {ts}")
                content.append(pil_to_jpeg_part(f, max_width=config.FRAME_MAX_DIM, quality=config.JPEG_QUALITY))

        return self._call_raw(content, preprocessing)

    # ------------------------------------------------------------------
    # Stage A helpers
    # ------------------------------------------------------------------

    def _format_visual_memory(self, visual_memory: list[tuple[str, str, float]]) -> str:
        """Format visual memory (characters/objects) for prompt injection."""        
        # If it's a list of tuples, format nicely
        if not visual_memory:
            return "[No characters identified]"
        
        lines = []
        for name, description, frame_ts in visual_memory:
            lines.append(f"  - {name}: {description} (frame: {frame_ts:.1f}s)")
        
        return "\n".join(lines)

    def _format_scene_caption(self, caption_text: str) -> str:
        data = _parse_json_response(caption_text)                                                                                                                     
        brief = data.get("brief_description", "").strip()                                                                                                               
        chars = data.get("appeared_characters", [])                                                                                                                     
        if chars:
            return f"{brief} [characters: {', '.join(f'<{c}>' for c in chars)}]"                                                                                        
        return brief                                                                                                                                                  

    def _select_characters(self, super_start: float, super_end: float) -> List[Tuple[str, str, float]]:
        """
        Table C: character selection for a 2-min super-segment.
        Returns list of (name, description, rep_frame_timestamp) tuples.
        Frame timestamps are derived from the frame indices reported by the VLM,
        which refer to positions in the n-frame list passed to it.
        """
        n = max(1, int((super_end - super_start) * config.CHAR_SELECT_FPS))
        frames, timestamps = self._extract_frames(super_start, super_end, n)
        if not frames:
            return []
        


        content = [PROMPT_CHAR_SELECT]
        
        for index, (f, ts) in enumerate(zip(frames, timestamps)):
                content.append(f"Frame Index={index} (timestamp {ts})\nTranscript: {self._transcript_for_timestamp(ts)}")
                content.append(pil_to_jpeg_part(f, max_width=config.FRAME_MAX_DIM, quality=config.JPEG_QUALITY))

        resp_text = self._call_raw(content, preprocessing=True)

        data = _parse_json_response(resp_text)  # propagate: bad char memory corrupts all captions in this super-segment

        for ch in data['character_details']:
            if ch['frame'] >= 30:
                print("ALARM: Invalid Frame selected")

        char_memory = []
        for d in data.get("character_details", []):
            fi = d.get("frame", 0)
            rep_frame_ts = (
                (super_start + super_end) / 2 if n == 1
                else super_start + fi * (super_end - super_start) / (n - 1)
            )
            char_memory.append((d["name"], d.get("description", ""), rep_frame_ts))
        return char_memory

    def _scene_split(self, start: float, end: float) -> List[Tuple[float, float]]:
        """
        Table A: split a 10s segment into scenes.
        Returns list of (scene_start, scene_end) pairs.
        """
        n = max(1, int((end - start) * config.CAPTION_FPS))
        frames, _ = self._extract_frames(start, end, n)

        resp_text = self._call(PROMPT_SCENE_SPLIT, frames, None, preprocessing=True)
        data = _parse_json_response(resp_text)
        single = data["single"]
        if single:
            return [(start, end)]
        transition_frames = data.get("transition_frames", [])
        if not transition_frames:
            raise ValueError("No transition frames found, despite single=False")

        # Convert frame indices to timestamps
        n_frames = len(frames)
        seg_dur = end - start
        boundaries = [start]
        for fi in sorted(set(transition_frames)):
            ts = start + (fi / (n_frames - 1)) * seg_dur
            boundaries.append(ts)
        boundaries.append(end)
        scenes = []
        for i in range(len(boundaries) - 1):
            if boundaries[i + 1] > boundaries[i]:
                scenes.append((boundaries[i], boundaries[i + 1]))
        return scenes if scenes else [(start, end)]

    def _scene_merge_check(self, prev_scene: Dict, next_start: float, next_end: float) -> bool:
        """
        Table B: check if the next scene is continuous with the previous scene.
        Returns True if they should be merged.
        """
        prev_frame, _ = self._extract_frames(prev_scene["start"], prev_scene["end"], 1)
        next_frames, _ = self._extract_frames(next_start, next_end, config.SCENE_MERGE_NEXT_FRAMES)
        if not prev_frame or not next_frames:
            return False
        content = [PROMPT_SCENE_MERGE]
        
        content.append("Scene 1:\n")
        content.append(pil_to_jpeg_part(prev_frame[0], max_width=config.FRAME_MAX_DIM, quality=config.JPEG_QUALITY))

        content.append("Scene 2:\n")
        content.extend([pil_to_jpeg_part(next_frame, max_width=config.FRAME_MAX_DIM, quality=config.JPEG_QUALITY) for next_frame in next_frames])
        resp = self._call_raw(content, preprocessing=True)
        return resp.strip().lower().startswith("yes")

    def _dense_caption(self, scene_start: float, scene_end: float,
                       visual_memory: List[Tuple[str, str, float]], prev_caption: str) -> str:
        """
        Table D: dense caption for one scene within a 10s segment.
        Returns the raw VLM response text.
        """
        n = max(1, int((scene_end - scene_start) * config.CAPTION_FPS))
        frames, timestamps = self._extract_frames(scene_start, scene_end, n)
        if not frames:
            return "[no frames]"

        transcript = self._transcript_for(scene_start, scene_end)
        prompt = PROMPT_DENSE_CAPTION.format(
            visual_memory=self._format_visual_memory(visual_memory),
            prev_caption=prev_caption or "[No previous scene]",
        )
        if transcript and "[No transcript available]" not in transcript:
            prompt += f"\n\nAudio transcript for this clip:\n{transcript}"

        content = [prompt]
        
        for f, ts in zip(frames, timestamps):
            content.append(f"Frame at timestamp {ts}")
            content.append(pil_to_jpeg_part(f, max_width=config.FRAME_MAX_DIM, quality=config.JPEG_QUALITY))

        for name, _, rep_ts in visual_memory:
            content.append(f"Representative frames for {name} at timestamp {rep_ts:1f}")
            content.append(pil_to_jpeg_part(self._extract_frame_at_timestamp(rep_ts), max_width=config.FRAME_MAX_DIM, quality=config.JPEG_QUALITY))
        
        return self._call_raw(content, True)

    def _char_merge(self,
                    set1_chars: List[Tuple[str, str, float]],
                    set2_chars: List[Tuple[str, str, float]]) -> Tuple[List[Tuple[str, str, float]], List[Tuple[str, str]]]:
        """
        Table E: find repeated characters across two super-segments.
        Returns list of (name_in_set1, name_in_set2) pairs; Set 1 name always wins.
        Representative frames are extracted from stored timestamps so indices remain valid.
        """
        set1_str = self._format_visual_memory(set1_chars)
        set2_str = self._format_visual_memory(set2_chars)

        prompt = PROMPT_CHAR_MERGE.format(set1_chars=set1_str, set2_chars=set2_str)

        content = [prompt]

        # Add Set 1 frames with explicit labels (set, name, timestamp)
        for name, _, ts in set1_chars:
            content.append(f"\nSet 1 - {name} (timestamp: {ts:.1f}s)")
            frame = self._extract_frame_at_timestamp(ts)
            content.append(pil_to_jpeg_part(frame))

        # Add Set 2 frames with explicit labels (set, name, timestamp)
        for name, _, ts in set2_chars:
            content.append(f"\nSet 2 - {name} (timestamp: {ts:.1f}s)")
            frame = self._extract_frame_at_timestamp(ts)
            content.append(pil_to_jpeg_part(frame))

        resp_text = self._call_raw(content, preprocessing=True)

        data = _parse_json_response(resp_text)
        repeated = data.get("repeated", [])

        set2_repeated = {rep_entry[1] for rep_entry in repeated}
        existing_names = {entry[0] for entry in set1_chars}

        result = []

        for set2_char in set2_chars:
            if set2_char[0] not in set2_repeated:
                # Avoid colliding with an existing global memory entry of the same name
                name, desc, ts = set2_char
                if name in existing_names:
                    suffix = 2
                    while f"{name}_{suffix}" in existing_names:
                        suffix += 1
                    name = f"{name}_{suffix}"
                existing_names.add(name)
                set1_chars.append((name, desc, ts))
            else:
                rep_entry = next(r for r in repeated if r[1] == set2_char[0])
                result.append((rep_entry[0], rep_entry[1]))
        
        return set1_chars, result

    def _caption_modify(self, old_description: str, modified_list: List[Tuple[str, str]]) -> str:
        """
        Table F: update captions with unified character names.
        Returns updated description text.
        """
        for old, new in modified_list:
            old_description = old_description.replace(f"<{old}>", f"<{new}>")
        return old_description

    # ------------------------------------------------------------------
    # Stage A: _build_captions (cached)
    # ------------------------------------------------------------------

    def _build_captions(self) -> List[Dict]:
        """
        Build dense scene captions for the full video. Cached to disk.
        Returns list of scene dicts sorted by start time.
        """
        cache_path = self._cache_dir / "captions.json"
        if cache_path.exists():
            with open(cache_path) as f:
                data = json.load(f)
            print(f"[MRVideo] Loaded {len(data)} scenes from cache ({cache_path})")
            return data

        print(f"[MRVideo] Building captions for {self.video_id} (duration={self.duration:.0f}s)")
        _caption_start = time.time()

        # Step 0: character selection per 2-min super-segment
        super_starts = []
        t = 0.0
        while t < self.duration:
            super_starts.append(t)
            t += config.CHAR_SEGMENT_SECS
        super_char_memories: List[List[Tuple[str, str, float]]] = []

        for ss in super_starts:
            se = min(ss + config.CHAR_SEGMENT_SECS, self.duration)
            visual_mem = self._select_characters(ss, se)
            super_char_memories.append(visual_mem)

            print(f"[MRVideo] Characters selected for super-seg {ss:.0f}-{se:.0f}s")


        # Steps 1-2: scene split + dense caption per 10s segment
        all_scenes: List[Dict] = []
        prev_caption = ""
        scene_global_idx = 0

        for super_idx, ss in enumerate(super_starts):
            se = min(ss + config.CHAR_SEGMENT_SECS, self.duration)
            visual_memory = super_char_memories[super_idx]

            # Divide super-segment into 10s segments
            seg_t = ss
            while seg_t < se:
                seg_end = min(seg_t + config.SEGMENT_SECS, se)

                # Scene split
                scenes = self._scene_split(seg_t, seg_end)
                print(scenes)

                # Scene merge (Table B): check if first scene of this segment
                # continues from the last scene of the previous segment
                if all_scenes and scenes:
                    first_start, first_end = scenes[0]
                    if self._scene_merge_check(all_scenes[-1], first_start, first_end):
                        print(f"Merge {all_scenes[-1]} with ({first_start}, {first_end})")
                        # Extend previous scene and re-caption it
                        prev_prev_caption = (
                            _extract_brief_description(all_scenes[-2]["caption"])
                            if len(all_scenes) > 1 else ""
                        )
                        all_scenes[-1]["end"] = first_end
                        all_scenes[-1]["caption"] = self._dense_caption(
                            all_scenes[-1]["start"], first_end, visual_memory, prev_prev_caption
                        )
                        prev_caption = _extract_brief_description(all_scenes[-1]["caption"])
                        scenes = scenes[1:]

                for scene_start, scene_end in scenes:
                    caption_text = self._dense_caption(
                        scene_start, scene_end, visual_memory, prev_caption
                    )
                    scene_dict = {
                        "scene_idx": scene_global_idx,
                        "start": scene_start,
                        "end": scene_end,
                        "super_idx": super_idx,
                        "caption": caption_text
                    }
                    all_scenes.append(scene_dict)
                    prev_caption = _extract_brief_description(caption_text)
                    scene_global_idx += 1

                seg_t = seg_end
            print(f"[MRVideo] Captioned super-seg {ss:.0f}-{se:.0f}s "
                  f"({scene_global_idx} scenes so far)")

        # Step 3: character merging across adjacent super-segments
        char_memory: List[Tuple[str, str, float]] = []

        for i in range(len(super_starts) - 1):
            set1 = char_memory if char_memory else super_char_memories[i]
            set2 = super_char_memories[i + 1]
            char_memory, repeated = self._char_merge(set1, set2)

            print(char_memory)
            if not repeated:
                continue

            # Build rename map: for set2 names that appear in repeated, rename to unified
            rename_map_s2: Dict[str, str] = {}
            for name1, name2 in repeated:
                # Set 1 name always wins (forward-pass invariant)
                if name2 != name1:
                    rename_map_s2[name2] = name1

            if not rename_map_s2:
                continue

            # Update captions in super-segment i+1
            ss_next = super_starts[i + 1]
            se_next = min(ss_next + config.CHAR_SEGMENT_SECS, self.duration)
            rename_list = [(old, new) for old, new in rename_map_s2.items()]

            for scene in all_scenes:
                if ss_next <= scene["start"] < se_next:
                    scene["caption"] = self._caption_modify(scene["caption"], rename_list)

            # Also update the visual memory for i+1 for future iterations
            super_char_memories[i + 1] = [
                (rename_map_s2.get(name, name), desc, ts)
                for name, desc, ts in super_char_memories[i + 1]
            ]

        with open(cache_path, "w") as f:
            json.dump(all_scenes, f, indent=2)
        _caption_elapsed = time.time() - _caption_start
        print(
            f"[MRVideo] Captions cached to {cache_path} ({len(all_scenes)} scenes) | "
            f"time={_caption_elapsed:.1f}s | "
            f"pre_in={sum(self._pre_in_tok)} pre_out={sum(self._pre_out_tok)} pre_think={sum(self._pre_th_tok)} tokens"
        )
        return all_scenes

    # ------------------------------------------------------------------
    # Stage B1: Question Intention Analysis
    # ------------------------------------------------------------------

    def _segment_intention(self, chunk_scenes: List[Dict], question: str) -> Dict:
        """Table G: segment intention analysis for a chunk of up to 32 scenes."""

        captions_str = "\n".join(
            f"({s['start']:.1f}, {s['end']:.1f}): {self._format_scene_caption(s['caption'])}"
            for s in chunk_scenes
        )
        # One middle frame per scene, labelled with timestamp
        prompt = PROMPT_SEGMENT_INTENTION.format(question=question, captions=captions_str)
        content = [prompt]
        for scene in chunk_scenes:
            f, ts = self._extract_frames(scene["start"], scene["end"], 1)
            if f:
                content.append(f"Scene ({scene['start']:.1f}s - {scene['end']:.1f}s), Frame shown at timestamp {ts[0]}:")
                content.append(pil_to_jpeg_part(f[0], max_width=config.FRAME_MAX_DIM, quality=config.JPEG_QUALITY))

        resp_text = self._call_raw(content, preprocessing=False)
        
        return _parse_json_response(resp_text)

    def _global_intention(self, segment_analyses: List[Dict], question: str) -> Dict:
        """Table H: global intention analysis from all chunk analyses."""
        analyses_str = "\n\n".join(
            f"Analysis {i+1}:\n{json.dumps(a, separators=(',', ':'))}"
            for i, a in enumerate(segment_analyses)
        )
        prompt = PROMPT_GLOBAL_INTENTION.format(question=question, segment_analyses=analyses_str)
        resp_text = self._call(prompt, [], None, preprocessing=False)
        
        return _parse_json_response(resp_text)

    def _run_intention_analysis(self, scenes: List[Dict], question: str) -> Dict:
        """Stage B1: chunk → segment intention → global intention."""
        chunks = [
            scenes[i: i + config.INTENTION_CHUNK_SIZE]
            for i in range(0, len(scenes), config.INTENTION_CHUNK_SIZE)
        ]
        if not chunks:
            return {"reasoning": "", "relevant_segments": [], "key_characters": [], "local_or_global": False}

        analyses = []
        for chunk_idx, chunk in enumerate(chunks):
            print(f"[MRVideo] Segment intention chunk {chunk_idx+1}/{len(chunks)}")
            analysis = self._segment_intention(chunk, question)
            analyses.append(analysis)

        print("[MRVideo] Running global intention analysis")
        return self._global_intention(analyses, question)

    # ------------------------------------------------------------------
    # Stage B2: Goal-Aware Analysis
    # ------------------------------------------------------------------

    def _query_proposal(self, global_intention: Dict, question: str) -> Dict:
        """Table I: propose local + global VLM queries."""
        prompt = PROMPT_QUERY_PROPOSAL.format(
            question=question,
            global_intention=json.dumps(global_intention, separators=(',', ':')),
        )
        resp_text = self._call(prompt, [], None, preprocessing=False)
        
        return _parse_json_response(resp_text)

    def _local_analysis(self, segment: list, local_question: str) -> str:
        """Goal-aware local VLM analysis for one scene (32 frames)."""
        frames, timestamps = self._extract_frames(segment[0], segment[1], config.FRAMES_LOCAL_ANALYSIS)
        transcript = self._transcript_for(segment[0], segment[1])
        prompt = f"Analyze the following video segment carefully to answer the question. If you can't answer the question please state so. \n\n{local_question}"
        prompt += f"\n\nScene ({segment[0]:.1f}s-{segment[1]:.1f}s)"
        if transcript and "[No transcript available]" not in transcript:
            prompt += f"\n\nAudio transcript:\n{transcript}"
        return self._call(prompt, frames, timestamps, preprocessing=False)

    def _global_analysis(self, relevant_segments: List[List], global_question: str) -> str:
        """Goal-aware global VLM analysis: 1 middle frame per relevant segment."""
        content = [f"You will be shown one frame per relevant video segment. Reason across all segments to answer the question.\n\n{global_question}"]
        for seg in relevant_segments:
            f, ts = self._extract_frames(seg[0], seg[1], config.FRAMES_GLOBAL_ANALYSIS)
            if f:
                content.append(f"Segment ({seg[0]:.1f}s-{seg[1]:.1f}s), Frame shown at timestamp {ts[0]}:")
                content.append(pil_to_jpeg_part(f[0], max_width=config.FRAME_MAX_DIM, quality=config.JPEG_QUALITY))

        return self._call_raw(content, preprocessing=False)

    def _answer_generation(self, question: str, global_intention: Dict,
                           proposals: Dict, local_analyses: List[Dict],
                           global_analysis: str) -> Dict:
        """Table J: final answer generation."""
        local_str = "\n\n".join(
            f"Segment ({a['start']:.1f}s-{a['end']:.1f}s):\n{a['analysis']}"
            for a in local_analyses
        )
        prompt = PROMPT_ANSWER_GENERATION.format(
            question=question,
            global_intention=json.dumps(global_intention, separators=(',', ':')),
            proposals=json.dumps(proposals, separators=(',', ':')),
            local_analyses=local_str or "[No local analyses performed]",
            global_analysis=global_analysis or "[No global analysis performed]",
        )
        resp_text = self._call(prompt, [], None, preprocessing=False)
        
        return _parse_json_response(resp_text)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, question: str) -> Dict:
        """Run the full MR Video pipeline and return the result dict."""

        # Stage A: build captions (cached)
        scenes = self._build_captions()
        print(scenes)
        print(f"[MRVideo] {len(scenes)} scenes loaded. Starting analysis for question.")

        # Stage B1: question intention analysis
        global_intention = self._run_intention_analysis(scenes, question)
        print(f"[MRVideo] Global intention: {len(global_intention.get('relevant_segments', []))} relevant segments")

        # Stage B2a: query proposal
        proposals = self._query_proposal(global_intention, question)
        local_q  = proposals["local_question"]
        global_q = proposals["global_question"]
        print(f"[MRVideo] Local Q: {local_q[:80]}...\nGlobal Q: {global_q[:80]}")

        # Find relevant scenes from global intention
        relevant_segs = global_intention["relevant_segments"]

        print(f"[MRVideo] Running local analysis on {len(relevant_segs)} segments")
        local_analyses = []
        for segment in relevant_segs:
            analysis = self._local_analysis(segment, local_q)
            local_analyses.append({
                "start": segment[0],
                "end": segment[1],
                "analysis": analysis,
            })

        print("[MRVideo] Running global analysis")
        global_analysis = self._global_analysis(relevant_segs, global_q)

        print("[MRVideo] Generating final answer")
        answer_dict = self._answer_generation(
            question, global_intention, proposals, local_analyses, global_analysis
        )
        final_answer = _extract_answer(answer_dict.get("answer", ""))

        return {
            "final_response": final_answer,
            "reasoning": answer_dict.get("reasoning", ""),
            "global_intention": global_intention,
            "proposals": proposals,
            "local_analyses": local_analyses,
            "token_usage": {
                "preprocessing": {
                    "input_tokens":   sum(self._pre_in_tok),
                    "output_tokens":  sum(self._pre_out_tok),
                    "thoughts_tokens": sum(self._pre_th_tok),
                },
                "agent": {
                    "input_tokens":   sum(self._agent_in_tok),
                    "output_tokens":  sum(self._agent_out_tok),
                    "thoughts_tokens": sum(self._agent_th_tok),
                },
            }
        }


# ---------------------------------------------------------------------------
# Caption parsing helpers
# ---------------------------------------------------------------------------

def _extract_brief_description(caption_text: str) -> str:
    """Extract brief_description from a JSON-formatted Table-D caption."""
    if not caption_text:
        return ""
    data = _parse_json_response(caption_text)
    return data.get("brief_description", "").strip()
