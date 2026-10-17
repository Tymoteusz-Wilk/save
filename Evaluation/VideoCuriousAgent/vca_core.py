import ast
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

from decord import VideoReader, cpu
from google import genai
from PIL import Image
from google.genai import types

from . import config
from ..gemini_utils import generate_with_retry, pil_to_jpeg_part
from ..video_utils import load_transcript


class VCAAgent:
    @staticmethod
    def _prune_memory_buffer(memory_buffer: List[Dict], max_size: int) -> List[Dict]:
        if max_size <= 0:
            return []
        if len(memory_buffer) <= max_size:
            return memory_buffer
        # Keep highest-score frames; for ties, keep the oldest entries.
        return sorted(
            memory_buffer,
            key=lambda item: (-float(item["score"]), int(item.get("order", 0))),
        )[:max_size]

    @staticmethod
    def _format_reward_history(reward_history: List[Dict[str, int | str]]) -> str:
        if not reward_history:
            return "No previous reward annotations yet."

        return "\n".join(
            (
                f"[{item['start_idx']}, {item['end_idx']}] || "
                f"Relevance Score: {item['score']} || "
                f"Explanation: {item['explanation']}"
            )
            for item in reward_history
        )

    def _load_transcript_for_timestamps(self, timestamps_sec: List[float]) -> str:
        if not timestamps_sec:
            return "[No transcript available]"

        transcript = load_transcript(
            self.asr_path,
            self.video_id,
            timestamps_sec,
            include_timestamps=True,
        )
        return transcript

    def reward_model_prompt_first_round(self, question, frame_indices, transcript):
        segment_lines: List[str] = []

        for i in range(1, len(frame_indices)):
            segment_lines.append(f"Segment {i-1}: [{frame_indices[i-1]}, {frame_indices[i]}]")


        segment_text = "\n".join(segment_lines)
        print(f"[VCA] Reward model received {len(segment_lines)} segments")

        return f"""
            You are acting as a reward model to guide the video question-answering process, with access to a {self.total_frames}-frame video ({self.video_duration_sec} seconds). You are provided with N uniformly sampled frames from the video, at the following frame indices: {",".join(map(str, frame_indices))}, which divide
            the video into N+1 distinct segments.
            Transcript aligned with these sampled frames:
            {transcript}
            
            {segment_text}
            
            Your task is to evaluate the relevance of each segment in answering the question below, to assist in identifying the segment(s)
            that most effectively answer the question.
            {question}
            First provide an explanation based on the specific details observed in each sub-segment, then assign a relevance score from 0 to
            100. Focus on each segment‘s alignment with the question.
            Hint: Since only the start and end frames of each segment are provided, first imagine the possible content within each segment
            based on these frames before making a decision.
            In your explanation, describe your reasoning process and any inferred details about the segment‘s content, using specific
            observations from the start and end frames as a basis for these inferences. Please give the answer in the format: {{"Segment #": {{explanation: str, score: int}}}}. It needs to be a valid Python literal.
        """
    
    
    def reward_model_prompt_subsequent_rounds(
        self,
        question,
        frame_indices,
        reward_history,
        transcript,
    ):
        segment_lines: List[str] = []

        for i in range(1, len(frame_indices)):
            segment_lines.append(f"Segment {i-1}: [{frame_indices[i-1]}, {frame_indices[i]}]")

        segment_text = "\n".join(segment_lines)
        reward_history_text = self._format_reward_history(reward_history)
        
        return f"""
            You are acting as a reward model in a multi-round video question-answering process. You have access to a {self.total_frames}-frame video ({self.video_duration_sec} seconds), along with results from a previous round of evaluation. In this round, one specific segment has been further
            divided to provide more detailed analysis. You are provided with N new sampled frames to assess these sub-segments in relation to
            the question, at the following frame indices: 
            {",".join(map(str, frame_indices))}
            Question:
            {question}
            In the last round, the video was divided into multiple segments, and each segment was evaluated for its relevance to the goal question. Here
            are the results from all previous rounds:
            {reward_history_text}

            In this round, segment [{frame_indices[0]}, {frame_indices[-1]}] has been further explored with new uniformly sampled frames, dividing it into new sub-segments:
            {segment_text}
            Your task is to evaluate these new sub-segments for relevance to the original goal question based on provided frames, to assist in
            identifying the segment(s) that most effectively answer the question, while considering the context and results from the previous
            rounds.
            First provide an explanation based on the specific details observed in each sub-segment, then assign a relevance score from 0 to
            100. Focus on each segment‘s alignment with the question, ensuring consistency with the scores and explanations from previous
            segments.

            Transcript aligned with these sampled frames:
            {transcript}
            Hint: Since only the start and end frames of each segment are provided, first imagine the possible content within each segment
            based on these frames before making a decision.
            In your explanation, describe your reasoning process and any inferred details about the segment‘s content, using specific
            observations from the start and end frames as a basis for these inferences. Please give the answer in the format: {{Segment #:
            {{explanation: str, score: int}}}}. It needs to be a valid Python literal.
        """

    def exploration_agent_prompt(self, question, memory_buffer, candidate_segments, transcript):
        memory_frame_indices = sorted(
            {
                int(item["frame_idx"])
                for item in memory_buffer
                if isinstance(item, dict) and "frame_idx" in item
            }
        )
        memory_frame_indices_text = (
            ", ".join(map(str, memory_frame_indices))
            if memory_frame_indices
            else "None"
        )

        candidate_lines: List[str] = []
        for i, segment in enumerate(candidate_segments):
            if not isinstance(segment, dict):
                continue
            start_idx = segment.get("start_idx")
            end_idx = segment.get("end_idx")
            score = segment.get("score")
            line = f"Candidate {i}: [{start_idx}, {end_idx}] || Relevance Score: {score}"
            candidate_lines.append(line)

        candidate_segments_text = (
            "\n".join(candidate_lines) if candidate_lines else "No candidate segments available yet."
        )

        return f"""
            You are a helpful assistant with access to a video that is {self.total_frames} frames long ({self.video_duration_sec} seconds).
            {question}
            You are tasked with exploring the video to gather the information needed to answer a specific question with complete
            confidence. At each step, you may select one segment of the video to examine. Once you choose a segment, you will receive a set of
            representative frames sampled from that segment. Use each exploration step strategically to uncover key details, progressively
            refining your understanding of the video's content. Continue exploring as needed until you have acquired all the information necessary
            to answer the question.
            Transcript aligned with current memory frames:
            {transcript}
            Memory buffer frame indices:
            [{memory_frame_indices_text}]
            Candidate segments to choose from:
            {candidate_segments_text}
            For each candidate segment, an auxiliary video assistant has already evaluated the relevance score with respect to the question.
            Focus on the most promising segment if more exploration is needed.
            If you need more exploration, respond with a valid Python literal in this format:
            {{"action": "explore", "start_idx": int, "end_idx": int}}
            If you already have enough information, respond with a valid Python literal in this format:
            {{"action": "answer", "answer": int, "reasoning": str}} for multiple choice questions, where the answer is the index of the correct choice.
            {{"action": "answer", "answer": float, "reasoning": str}} for questions requiring a numerical answer.
            Hint: Do not rush to provide an answer. Take time to verify details and gather sufficient information before concluding. Approach
            each question as a step toward building a comprehensive understanding, ensuring accuracy over speed.
            You must always return a valid Python literal.
        """

    def exploration_agent_prompt_force_answer(self, question, memory_buffer, candidate_segments, transcript):
        memory_frame_indices = sorted(
            {
                int(item["frame_idx"])
                for item in memory_buffer
                if isinstance(item, dict) and "frame_idx" in item
            }
        )
        memory_frame_indices_text = (
            ", ".join(map(str, memory_frame_indices))
            if memory_frame_indices
            else "None"
        )

        candidate_lines: List[str] = []
        for i, segment in enumerate(candidate_segments):
            if not isinstance(segment, dict):
                continue
            start_idx = segment.get("start_idx")
            end_idx = segment.get("end_idx")
            score = segment.get("score")
            line = f"Candidate {i}: [{start_idx}, {end_idx}] || Relevance Score: {score}"
            candidate_lines.append(line)

        candidate_segments_text = (
            "\n".join(candidate_lines) if candidate_lines else "No candidate segments available yet."
        )

        return f"""
            You are a helpful assistant with access to a video that is {self.total_frames} frames long ({self.video_duration_sec} seconds).
            {question}
            Transcript aligned with current memory frames:
            {transcript}
            Memory buffer frame indices:
            [{memory_frame_indices_text}]
            Candidate segments considered during exploration:
            {candidate_segments_text}
            Exploration is over. You must now provide your final answer.
            Respond with a valid Python literal in this format:
            {{"action": "answer", "answer": int, "reasoning": str}} for multiple choice questions, where the answer is the index of the correct choice.
            {{"action": "answer", "answer": float, "reasoning": str}} for numerical questions.
            You MUST always return only one valid Python literal.
        """

    @staticmethod
    def _parse_exploration_response(response_text: str) -> Dict[str, int | str] | None:
        match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if not match:
            return None

        try:
            parsed = ast.literal_eval(match.group(0))
        except (SyntaxError, ValueError):
            return None

        if not isinstance(parsed, dict):
            return None

        action = str(parsed.get("action", "")).strip().lower()
        if action == "explore":
            try:
                start_idx = int(parsed.get("start_idx"))
                end_idx = int(parsed.get("end_idx"))
            except (TypeError, ValueError):
                return None
            return {"action": "explore", "start_idx": start_idx, "end_idx": end_idx}

        if action == "answer":
            answer = parsed.get("answer")
            return {
                "action": "answer",
                "answer": answer,
                "reasoning": str(parsed.get("reasoning")).strip(),
            }

        return None


    @staticmethod
    def _extract_reward_scores(response_text: str) -> List[Dict[str, int | str]]:
        match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if not match:
            return []

        try:
            parsed = ast.literal_eval(match.group(0))
        except (SyntaxError, ValueError):
            return []

        if not isinstance(parsed, dict):
            return []

        scores: List[Dict[str, int | str]] = []
        for segment_name, payload in parsed.items():
            if not isinstance(payload, dict):
                continue

            segment_idx = None
            if isinstance(segment_name, int):
                segment_idx = segment_name
            elif isinstance(segment_name, str):
                match = re.search(r"(\d+)", segment_name)
                if match:
                    segment_idx = int(match.group(1))
            if segment_idx is None:
                continue

            explanation = payload.get("explanation")
            score = payload.get("score")
            try:
                scores.append({
                    "segment_idx": int(segment_idx),
                    "explanation": str(explanation).strip(),
                    "score": int(score),
                })
            except (TypeError, ValueError):
                continue

        return scores


    def __init__(
        self,
        video_path: Path,
        asr_path: Path
    ):
        self.video_path = video_path
        self.asr_path = asr_path
        self.video_id = Path(video_path).stem
        try:
            vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        except Exception as exc:
            raise ValueError(f"Failed to open video: {video_path}") from exc

        self.total_frames = int(len(vr))
        self.fps = float(vr.get_avg_fps() or 0.0)

        if self.fps <= 0:
            self.fps = 1.0
        self.video_duration_sec = (
            self.total_frames / self.fps if self.total_frames > 0 else 0.0
        )

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        self.client = genai.Client(api_key=api_key)
        


    @staticmethod
    def _uniform_frame_indices(
        start_frame_idx: int,
        end_frame_idx: int,
        num_samples: int,
    ) -> List[int]:
        if num_samples <= 0 or end_frame_idx < start_frame_idx:
            return []

        segment_length = end_frame_idx - start_frame_idx + 1
        if segment_length <= 0:
            return []

        # Return exactly num_samples when possible; if segment is shorter,
        # return all available frame indices in the segment.
        sample_count = min(segment_length, num_samples)
        if sample_count == 1:
            return [start_frame_idx]

        span = end_frame_idx - start_frame_idx
        indices: List[int] = []
        for i in range(sample_count):
            idx = start_frame_idx + round((i * span) / (sample_count - 1))
            idx = max(start_frame_idx, min(idx, end_frame_idx))
            indices.append(idx)

        return indices

    def _sample_uniform_frames_for_gemini(
        self,
        video_path: Path,
        start_frame_idx: int,
        end_frame_idx: int,
    ) -> Tuple[List[types.Part], Dict[str, List[float] | List[int]]]:
        try:
            vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        except Exception as exc:
            raise ValueError(f"Failed to open video: {video_path}") from exc

        frame_indices = self._uniform_frame_indices(
            start_frame_idx,
            end_frame_idx,
            config.NUM_SAMPLED_FRAMES_PER_STEP,
        )

        if not frame_indices:
            raise ValueError(
                f"No frames could be sampled from video segment [{start_frame_idx}, {end_frame_idx}]"
            )

        gemini_parts: List[types.Part] = []
        sampled_indices: List[int] = []
        timestamps_sec: List[float] = []

        total_frames = len(vr)
        for frame_idx in frame_indices:
            if frame_idx < 0 or frame_idx >= total_frames:
                continue

            try:
                frame_rgb = vr[frame_idx].asnumpy()
            except Exception:
                continue
            if frame_rgb is None:
                continue

            frame_pil = Image.fromarray(frame_rgb).convert("RGB")

            gemini_parts.append(
                pil_to_jpeg_part(
                    frame_pil,
                    max_width=None,
                    quality=config.JPEG_QUALITY,
                )
            )
            sampled_indices.append(frame_idx)
            timestamps_sec.append(frame_idx / self.fps)

        if not gemini_parts:
            raise ValueError(f"Frame extraction failed for video: {video_path}")

        metadata: Dict[str, List[float] | List[int]] = {
            "frame_indices": sampled_indices,
            "timestamps_sec": timestamps_sec,
        }

        print(f"[VCA] Sampled {len(sampled_indices)} frames")

        return gemini_parts, metadata


    def run(self, question: str):
        reward_history = []  # Stores: Segment start, Segment end, Relevance Score, Reward Model Annotations
        memory_buffer = []
        candidate_segments = []
        trajectory = []
        input_tokens_list = []
        output_tokens_list = []
        thoughts_tokens_list = []

        def _add_usage(u):
            nonlocal input_tokens_list, output_tokens_list, thoughts_tokens_list
            if not u:
                return
            input_tokens_list.append(u.prompt_token_count or 0)
            output_tokens_list.append(u.candidates_token_count or 0)
            thoughts_tokens_list.append(u.thoughts_token_count or 0)

        self.token_usage = {
            "input_tokens": input_tokens_list,
            "output_tokens": output_tokens_list,
            "thoughts_tokens": thoughts_tokens_list,
        }
        next_memory_order = 0

        next_segment = (0, self.total_frames - 1)
        iterations = 0

        while iterations < config.MAX_ITERATIONS:
            print(
                f"[VCA] Iteration {iterations + 1}/{config.MAX_ITERATIONS} | "
                f"Exploring segment [{next_segment[0]}, {next_segment[1]}]"
            )
            gemini_parts, sample_metadata = self._sample_uniform_frames_for_gemini(
                self.video_path,
                next_segment[0],
                next_segment[1]
            )
            segment_transcript = self._load_transcript_for_timestamps(
                [float(ts) for ts in sample_metadata["timestamps_sec"]]
            )
            reward_model_prompt = (
                self.reward_model_prompt_first_round(
                    question,
                    sample_metadata["frame_indices"],
                    segment_transcript,
                )
                if iterations == 0
                else self.reward_model_prompt_subsequent_rounds(
                    question,
                    sample_metadata["frame_indices"],
                    reward_history,
                    segment_transcript,
                )
            )

            contents: List[str | types.Part] = [reward_model_prompt]
            for frame_idx, gemini_part in zip(sample_metadata["frame_indices"], gemini_parts):
                contents.append(f"[FRAME idx={frame_idx}]")
                contents.append(gemini_part)

            response = generate_with_retry(
                self.client,
                config.GEMINI_VLM_MODEL_NAME,
                contents,
                temperature=config.TEMPERATURE)
            _add_usage(getattr(response, "usage_metadata", None))
            reward_scores = self._extract_reward_scores(response.text or "")
            top_rewards = sorted(
                reward_scores,
                key=lambda item: int(item["score"]),
                reverse=True,
            )[:3]
            print(f"[VCA] Reward model returned:\n {response.text}")
            print(f"[VCA] Reward model returned {len(reward_scores)} segment scores")
            if top_rewards:
                print(
                    "[VCA] Top reward segments: "
                    + ", ".join(
                        f"s{int(item['segment_idx'])}={int(item['score'])}"
                        for item in top_rewards
                    )
                )
            reward_by_segment_idx = {
                int(reward["segment_idx"]): reward for reward in reward_scores
            }

            new_memory_items: List[Dict] = []
            for frame_pos, (frame_idx, gemini_part) in enumerate(
                zip(sample_metadata["frame_indices"], gemini_parts)
            ):
                if frame_pos == 0:
                    left_segment = right_segment = reward_by_segment_idx.get(frame_pos)
                elif frame_pos == len(sample_metadata["frame_indices"]) - 1:
                    left_segment = right_segment = reward_by_segment_idx.get(frame_pos - 1)
                else:
                    left_segment = reward_by_segment_idx.get(frame_pos - 1)
                    right_segment = reward_by_segment_idx.get(frame_pos)

                neighbor_scores: List[float] = []
                if left_segment is not None:
                    neighbor_scores.append(float(left_segment["score"]))
                if right_segment is not None:
                    neighbor_scores.append(float(right_segment["score"]))
                frame_score = (
                    sum(neighbor_scores) / len(neighbor_scores)
                    if neighbor_scores
                    else 0.0
                )

                new_memory_items.append(
                    {
                        "frame_idx": frame_idx,
                        "frame": gemini_part,
                        "score": frame_score,
                        "order": next_memory_order,
                    }
                )
                next_memory_order += 1

            memory_buffer = self._prune_memory_buffer(
                memory_buffer + new_memory_items,
                config.MEMORY_BUFFER_SIZE,
            )
            print(
                f"[VCA] Memory buffer size: {len(memory_buffer)} "
                f"(max {config.MEMORY_BUFFER_SIZE})"
            )

            for reward in reward_scores:
                segment_idx = int(reward["segment_idx"])
                if segment_idx < 0 or segment_idx >= len(sample_metadata["frame_indices"]) - 1:
                    continue

                reward_history.append({
                    "start_idx": sample_metadata["frame_indices"][segment_idx],
                    "end_idx": sample_metadata["frame_indices"][segment_idx + 1],
                    "score": reward["score"],
                    "explanation": reward["explanation"],
                })

                candidate_segments.append({
                    "start_idx": sample_metadata["frame_indices"][segment_idx],
                    "end_idx": sample_metadata["frame_indices"][segment_idx + 1],
                    "score": reward["score"]
                })

            exploration_prompt = self.exploration_agent_prompt(
                question,
                memory_buffer,
                candidate_segments,
                self._load_transcript_for_timestamps(
                    sorted({int(item["frame_idx"]) / self.fps for item in memory_buffer})
                ),
            )
            exploration_contents: List[str | types.Part] = [exploration_prompt]
            for memory_item in memory_buffer:
                frame_idx = memory_item.get("frame_idx")
                frame_part = memory_item.get("frame")
                if frame_part is None:
                    continue
                exploration_contents.append(
                    f"[MEMORY FRAME idx={frame_idx}]"
                )
                exploration_contents.append(frame_part)

            exploration_response = generate_with_retry(
                self.client,
                config.GEMINI_VLM_MODEL_NAME,
                exploration_contents,
                temperature=config.TEMPERATURE
            )
            _add_usage(getattr(exploration_response, "usage_metadata", None))
            exploration_text = exploration_response.text or ""
            parsed_exploration = self._parse_exploration_response(exploration_text)
            print(f"[VCA] Exploration decision: {parsed_exploration}")

            trajectory.append(
                {
                    "iteration": iterations,
                    "segment": [next_segment[0], next_segment[1]],
                    "reward_frame_timestamps_sec": [
                        float(ts) for ts in sample_metadata["timestamps_sec"]
                    ],
                    "reward_response": response.text or "",
                    "exploration_response": exploration_text,
                }
            )

            if parsed_exploration and parsed_exploration["action"] == "explore":
                start_idx = int(parsed_exploration["start_idx"])
                end_idx = int(parsed_exploration["end_idx"])

                if 0 <= start_idx <= end_idx < self.total_frames:
                    next_segment = (start_idx, end_idx)
                    removed = False
                    filtered_candidates = []
                    for segment in candidate_segments:
                        if (
                            not removed
                            and segment.get("start_idx") == start_idx
                            and segment.get("end_idx") == end_idx
                        ):
                            removed = True
                            continue
                        filtered_candidates.append(segment)
                    candidate_segments = filtered_candidates

            elif parsed_exploration and parsed_exploration["action"] == "answer":
                final_answer = parsed_exploration["answer"]
                final_reasoning = str(parsed_exploration.get("reasoning")).strip()
                frames_observed = sorted(
                    {int(item["frame_idx"]) / self.fps for item in memory_buffer}
                )
                return {
                    "final_response": final_answer,
                    "reasoning": final_reasoning,
                    "token_usage": self.token_usage,
                    "trajectory": trajectory,
                    "frames_observed": frames_observed,
                }

            iterations += 1

        print("[VCA] Max iterations reached. Forcing final answer step.")
        final_prompt = self.exploration_agent_prompt_force_answer(
            question,
            memory_buffer,
            candidate_segments,
            self._load_transcript_for_timestamps(
                sorted({int(item["frame_idx"]) / self.fps for item in memory_buffer})
            ),
        )
        final_contents: List[str | types.Part] = [final_prompt]
        for memory_item in memory_buffer:
            frame_idx = memory_item.get("frame_idx")
            frame_part = memory_item.get("frame")
            if frame_part is None:
                continue
            final_contents.append(f"[MEMORY FRAME idx={frame_idx}]")
            final_contents.append(frame_part)

        final_response = generate_with_retry(
            self.client,
            config.GEMINI_VLM_MODEL_NAME,
            final_contents,
            temperature=config.TEMPERATURE
        )
        _add_usage(getattr(final_response, "usage_metadata", None))
        final_text = final_response.text or ""
        print(f"Final Response:\n{final_text}")
        parsed_final = self._parse_exploration_response(final_text)

        if parsed_final["action"] != "answer":
            raise ValueError("Invalid Action as last action")

        final_answer = parsed_final["answer"]
        final_reasoning = str(parsed_final.get("reasoning")).strip()
        print(f"[VCA] Final forced answer: {final_answer}")
        
        frames_observed = sorted(
            {int(item["frame_idx"]) / self.fps for item in memory_buffer}
        )
        return {
            "final_response": final_answer,
            "reasoning": final_reasoning,
            "token_usage": self.token_usage,
            "trajectory": trajectory,
            "frames_observed": frames_observed,
        }
