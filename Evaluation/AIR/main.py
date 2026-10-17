import argparse
import os
from pathlib import Path
import sys
from typing import Dict

from google import genai
from sklearn.mixture import GaussianMixture

from ..eval_utils import DatasetConfig, minerva_config, lvbench_config, vsibench_config, egoschema_config, run_evaluation_without_timestamps, VideoEnvironment
from ..gemini_utils import generate_with_retry
from .clip_utils import *
from .prompts import *
from .parsing import parse_frame_analysis_json
from ..vsibench_utils import extract_na_answer, compute_mra
from ..minerva_eval_utils import extract_answer

from . import config

# CLIP model = EVA02-L-14

class AIR:
    def __init__(self, config: Dict, cache_dir: Path, clip_components, client):
        self.config = config
        self.client = client
        self.video_env = VideoEnvironment(config["video_path"], config["asr_path"])
        self.cache_dir = cache_dir

        self.video_id = config["video_path"].stem

        if self.video_env.duration <= 100:
            self.clip_fps = 3.0
            self.merge_gap_seconds = 2
            self.min_segment_frames = 1
            self.gmm_coefficient = 0.5
            self.min_event_length = 15
            self.min_frame_distance = 20
        else:
            self.clip_fps = 2.0
            self.merge_gap_seconds = 30
            self.min_segment_frames = 2
            self.gmm_coefficient = 0.8
            self.min_event_length = 30
            self.min_frame_distance = 30

        self.N_candidate = 24
        self.adaptive_budget = 32
        self.max_frames_per_event = 5
        self.clip_i2t_threshold = 0.2
        self.max_iteration = 6
        self.sub_batch = 12
        self.low_score_threshold = 2
        self.clip_i2t_threshold = 0.2

        self.model, self.preprocess, self.tokenizer = clip_components

    @property
    def cache_file(self):
        return Path(self.cache_dir) / f"{self.video_id}.npy"

    @property
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


    @torch.inference_mode()
    def compute_video_query_similarity(self, video_path: Path, question: str):
        self.text_features = encode_text_clip(question, self.model, self.tokenizer)

        all_frame_features = encode_video_clip(video_path, self.cache_file, self.clip_fps, self.model, self.preprocess)

        # Compute CLIP similarity
        frame_indices, embeddings = zip(*sorted(all_frame_features.items()))
        image_features = torch.as_tensor(
            np.stack(embeddings),
            dtype=torch.float32
        )

        image_features = image_features.to(self.device)

        text_features_normalized = self.text_features.float()

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features_normalized = text_features_normalized / text_features_normalized.norm(dim=-1, keepdim=True)

        similarities =( text_features_normalized @ image_features.T).squeeze(0)
        raw_similarities = similarities

        min_s = float(similarities.min().item())
        max_s = float(similarities.max().item())

        if max_s - min_s < 1e-8:
            normalized_similarities = torch.full_like(raw_similarities, 0.5)
        else:
            normalized_similarities = (
                raw_similarities - min_s
            ) / (max_s - min_s)

        return (
            normalized_similarities.detach().cpu().numpy(),
            raw_similarities.detach().cpu().numpy(),
            frame_indices,
            min_s,
            max_s,
        )

    def find_relevant_segments(self, similarities, frame_indices, min_segment_frames, video_fps, merge_gap_seconds, gmm_coefficient):
        segments = []

        similarities = np.asarray(similarities)

        gmm = GaussianMixture(n_components=2, random_state=42)
        gmm.fit(similarities.reshape(-1, 1))
        means = gmm.means_.flatten()
        stds = np.sqrt(gmm.covariances_.flatten())
        high_mean_idx = np.argmax(means)
        threshold = means[high_mean_idx] - gmm_coefficient * stds[high_mean_idx]
        threshold = max(threshold, (means[0] + means[1]) / 2)

        above_threshold = similarities >= threshold

        if not np.any(above_threshold):
            return segments     

        current_start = None
        current_frames = []

        for i, is_above in enumerate(above_threshold):
            if is_above:
                if current_start is None:
                    current_start = i
                    current_frames = [i]
                    current_start = i
                    current_frames = [i]
                else:
                    current_frames.append(i)
            else:
                if current_start is not None and len(current_frames) >= min_segment_frames:
                    segment_sims = similarities[current_frames]
                    segments.append({
                        'start_idx': current_start,
                        'end_idx': current_frames[-1],
                        'start_frame': frame_indices[current_start],
                        'end_frame': frame_indices[current_frames[-1]],
                        'start_time': frame_indices[current_start] / video_fps,
                        'end_time': frame_indices[current_frames[-1]] / video_fps,
                        'duration': (frame_indices[current_frames[-1]] - frame_indices[current_start]) / video_fps,
                        'num_frames': len(current_frames),
                        'avg_similarity': segment_sims.mean(),
                        'max_similarity': segment_sims.max(),
                        'min_similarity': segment_sims.min(),
                        'frame_indices': current_frames
                    })
                    current_start = None
                    current_frames = []

        if current_start is not None and len(current_frames) >= min_segment_frames:
            segment_sims = similarities[current_frames]
            segments.append({
                'start_idx': current_start,
                'end_idx': current_frames[-1],
                'start_frame': frame_indices[current_start],
                'end_frame': frame_indices[current_frames[-1]],
                'start_time': frame_indices[current_start] / video_fps,
                'end_time': frame_indices[current_frames[-1]] / video_fps,
                'duration': (frame_indices[current_frames[-1]] - frame_indices[current_start]) / video_fps,
                'num_frames': len(current_frames),
                'avg_similarity': segment_sims.mean(),
                'max_similarity': segment_sims.max(),
                'min_similarity': segment_sims.min(),
                'frame_indices': current_frames
            })

        if merge_gap_seconds > 0 and len(segments) > 1:
            merged_segments = []
            current_segment = segments[0]

            for next_segment in segments[1:]:
                gap = next_segment['start_time'] - current_segment['end_time']

                if gap <= merge_gap_seconds:
                    all_frames = current_segment['frame_indices'] + next_segment['frame_indices']
                    all_sims = similarities[all_frames] # Only frames from the two segments? No frames from between the two segments?

                    current_segment = {
                        'start_idx': current_segment['start_idx'],
                        'end_idx': next_segment['end_idx'],
                        'start_frame': current_segment['start_frame'],
                        'end_frame': next_segment['end_frame'],
                        'start_time': current_segment['start_time'],
                        'end_time': next_segment['end_time'],
                        'duration': next_segment['end_time'] - current_segment['start_time'],
                        'num_frames': len(all_frames),
                        'avg_similarity': all_sims.mean(),
                        'max_similarity': all_sims.max(),
                        'min_similarity': all_sims.min(),
                        'frame_indices': all_frames
                    }
                else:
                    merged_segments.append(current_segment)
                    current_segment = next_segment

            merged_segments.append(current_segment)
            segments = merged_segments

        segments.sort(key=lambda x: x['start_time'])

        return segments


    def adaptive_initial_sampling(self, event_splits, similarities, frame_indices, max_frames_per_event, min_event_length):
        event_data = []
        initial_target = max(self.N_candidate * 2, self.adaptive_budget * 2)

        for event in event_splits:
            start_frame = int(event[0])
            end_frame = int(event[1])

            length = end_frame - start_frame + 1

            avg_similarity = 0.0
            event_sims = []
            clip_count = 0

            for i, frame_idx in enumerate(frame_indices):
                if start_frame <= frame_idx <= end_frame:
                    event_sims.append(similarities[i])

            clip_count = len(event_sims)
            if event_sims:
                avg_similarity = np.mean(event_sims)

            event_data.append({
                'start': start_frame,
                'end': end_frame,
                'length': length,
                'avg_similarity': avg_similarity,
                'clip_count': clip_count,
                'allocated_frames': 1
            })

        if len(event_data) > initial_target:
            event_data.sort(key=lambda x: x['avg_similarity'], reverse=True)
            selected_events = []
            selected_frames = 0

            for event in event_data:
                if selected_frames < initial_target:
                    event["allocated_frames"] = 1
                    selected_events.append(event)
                    selected_frames += 1
                else:
                    break

            valid_events = selected_events
        else:
            valid_events = event_data

            valid_events.sort(key=lambda x: x['avg_similarity'], reverse=True)
            for event in valid_events:
                event['allocated_frames'] = 1

            allocated_count = len(valid_events)

            event_index = 0
            while allocated_count < initial_target:
                event = valid_events[event_index]
                if event['allocated_frames'] < min(event['length'], max_frames_per_event):
                    event['allocated_frames'] += 1
                    allocated_count += 1

                event_index = (event_index + 1) % len(valid_events)

                all_maxed = all(
                    e['allocated_frames'] >= min(e['length'], max_frames_per_event)
                    for e in valid_events
                )
                if all_maxed:
                    break

        sampled_indices = []

        for event in valid_events:
            start_frame = event['start']
            end_frame = event['end']
            num_frames = event['allocated_frames']
            event_length = event['length']

            if event_length <= min_event_length:
                mid_frame = (start_frame + end_frame) // 2
                in_range_indices = [idx for idx in frame_indices
                                    if start_frame <= idx <= end_frame]
                if in_range_indices:
                    closest_idx = min(in_range_indices,
                                        key=lambda x: abs(x - mid_frame))
                    sampled_indices.append(closest_idx)
                continue

            event_points = []
            for i, frame_idx in enumerate(frame_indices):
                if start_frame <= frame_idx <= end_frame:
                    event_points.append((frame_idx, similarities[i]))

            if event_points:
                event_points.sort(key=lambda x: x[1], reverse=True)

                selected_count = min(num_frames, len(event_points))
                selected_indices = [point[0] for point in event_points[:selected_count]]

                sampled_indices.extend(sorted(selected_indices))

        sampled_indices = sorted(list(set(sampled_indices)))

        if not sampled_indices:
            sampled_indices = list(np.linspace(0, self.video_env.total_frames - 1, min(8, self.video_env.total_frames), dtype=int))

        return sampled_indices


    def analyze_frames_with_query(self, frame_indices: list, query: str, sub_batch_size: int):
        frames = []
        for frame_index in frame_indices:
            frames.append(self.video_env.get_frame_at(frame_index))

        print(frames)
        print(frame_indices)

        num_sub_batches = (len(frames) + sub_batch_size - 1) // sub_batch_size

        all_scores = []
        all_responses = []
        all_usage = []

        for j in range(num_sub_batches):
            start_idx = j * sub_batch_size
            end_idx = min((j + 1) * sub_batch_size, len(frames))
            batch_frames = frames[start_idx:end_idx]

            # Build Gemini contents
            contents = []
            for batch_index, batch_frame in enumerate(batch_frames):
                contents.append(f"Frame, Index={batch_index}")
                contents.append(batch_frame)

            analysis_prompt = ANALYSIS_PROMPT_TEMPLATE.format(query=query, start=0, end=len(batch_frames)-1)

            contents.append(analysis_prompt)
            last_validation_error = None

            for attempt in range(1, config.MAX_VALIDATION_ATTEMPTS_ANALYSIS+1):
                if attempt > 1:
                  contents.append(
                      "Your previous response was invalid. "
                      f"Validation error: {last_validation_error}. "
                  )

                response = generate_with_retry(self.client, config.MODEL_NAME, contents)

                if attempt > 1:
                    contents.pop()

                usage = response.usage_metadata
                all_usage.append(usage)

                try:
                    response_text = response.text.strip()
                except Exception as exc:
                    response_text = ""

                try:
                    batch_scores = parse_frame_analysis_json(response_text, len(batch_frames))
                except Exception as exc:
                    last_validation_error = exc
                else:
                    last_validation_error = None
                    break

            if last_validation_error:
                raise last_validation_error

            all_scores.extend(batch_scores)
            all_responses.append(response_text)


        return all_scores, all_responses, all_usage
        


    def iteration_algorithm(self, sampled_frames_indices, clip_similarities, raw_clip_similarities, clip_frame_indices, question: str, min_s, max_s):
        dense_query_sim = np.full(self.video_env.total_frames, np.nan)
        raw_dense_query_sim = np.full(self.video_env.total_frames, np.nan)

        for i, idx in enumerate(clip_frame_indices):
            dense_query_sim[idx] = clip_similarities[i]
            raw_dense_query_sim[idx] = float(raw_clip_similarities[i])

        F_probe = list(sampled_frames_indices)
        F_final = []
        iteration = 1
        early_stop = False

        # VLM relevance scores
        dense_analyzed_query_sim = np.full(self.video_env.total_frames, np.nan)

        vlm_responses_by_iteration = []
        vlm_usage_total = []

        while iteration <= self.max_iteration and not early_stop:

            new_sampled_indices, dense_analyzed_query_sim, updated_sampled, early_stop, vlm_responses, vlm_usage = self.iteration_step(F_probe, dense_query_sim, dense_analyzed_query_sim, question, iteration)
            vlm_responses_by_iteration.append(vlm_responses)
            vlm_usage_total.extend(vlm_usage)
            new_frames = self.video_env.get_frames_at(new_sampled_indices)

            for frame_idx, pil_image in zip(new_sampled_indices, new_frames):
                with torch.no_grad():
                    image_features = encode_images_clip(
                        [pil_image],
                        self.model,
                        self.preprocess
                    )

                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features_normalized = self.text_features / self.text_features.norm(dim=-1, keepdim=True)
                clip_i2t_sim = (text_features_normalized @ image_features.T).item()

                # update the original sim using raw_clip_sims
                if clip_i2t_sim > max_s:
                    max_s = clip_i2t_sim
                    min_val = min_s
                    max_val = max_s
                    range_val = max_val - min_val
                    if range_val > 1e-8:
                        valid_mask = ~np.isnan(raw_dense_query_sim)
                        dense_query_sim[valid_mask] = (raw_dense_query_sim[valid_mask] - min_val) / range_val
                        dense_query_sim[valid_mask] = np.clip(dense_query_sim[valid_mask], 0, 1)

                elif clip_i2t_sim < min_s:
                    min_s = clip_i2t_sim
                    min_val = min_s
                    max_val = max_s
                    range_val = max_val - min_val
                    if range_val > 1e-8:
                        valid_mask = ~np.isnan(raw_dense_query_sim)
                        dense_query_sim[valid_mask] = (raw_dense_query_sim[valid_mask] - min_val) / range_val
                        dense_query_sim[valid_mask] = np.clip(dense_query_sim[valid_mask], 0, 1)

                clip_i2t_sim_norm = (clip_i2t_sim - min_s) / \
                                (max_s - min_s + 1e-8)
                clip_i2t_sim_norm = np.clip(clip_i2t_sim_norm, 0, 1)

                dense_query_sim[frame_idx] = clip_i2t_sim_norm
                raw_dense_query_sim[frame_idx] = clip_i2t_sim

            filtered_indices = [
                idx for idx in new_sampled_indices if dense_query_sim[idx] >= self.clip_i2t_threshold
            ]
            filtered_updated_indices = [
                idx for idx in updated_sampled if dense_query_sim[idx] >= self.clip_i2t_threshold
            ]
            # filtered_updated_indices = updated_sampled
            F_probe = sorted(list(set(F_probe + filtered_updated_indices + filtered_indices)))  # update F
            F_final = sorted(list(set(F_final + filtered_updated_indices)))

            if not filtered_indices:

                iteration += 1
                continue

            iteration += 1

        if len(F_final) == 0:
            F_final = sampled_frames_indices[:min(self.adaptive_budget, len(sampled_frames_indices))]

        if len(F_final) > self.adaptive_budget:
            final_scores = []
            for idx in F_final:
                clip_score = dense_query_sim[idx] if not np.isnan(dense_query_sim[idx]) else 0.5
                vlm_score = dense_analyzed_query_sim[idx] if not np.isnan(dense_analyzed_query_sim[idx]) else 0

                if vlm_score > 0:
                    combined = clip_score / 4 + vlm_score / 5
                else:
                    combined = clip_score
                final_scores.append({'idx': idx, 'score': combined})

            final_scores.sort(key=lambda x: x['score'], reverse=True)

            final_selection = []
            selected_indices = []

            for item in final_scores:
                current_idx = item['idx']
                is_valid_distance = True

                for selected_idx in selected_indices:
                    if abs(current_idx - selected_idx) < self.min_frame_distance:
                        is_valid_distance = False
                        break

                if is_valid_distance:
                    final_selection.append(item)
                    selected_indices.append(current_idx)

                if len(final_selection) >= self.adaptive_budget:
                    break

            F_final = sorted([item['idx'] for item in final_selection])


        return F_final, vlm_responses_by_iteration, vlm_usage_total



    def iteration_step(self, probed_indices, query_sim: np.ndarray, analyze_sim: np.ndarray, question: str, iteration: int):
        weights = {'length': 0.2, 'complexity': 0.5}

        total_frames = len(query_sim)
        combined_sim = query_sim.copy()
        has_vlm_info = not np.all(np.isnan(analyze_sim))

        already_analyzed = []

        if has_vlm_info:
            for i in range(total_frames):
                if not np.isnan(analyze_sim[i]):
                    combined_sim[i] = np.nansum(query_sim[i]) / 2 + analyze_sim[i] / 4.0
                    already_analyzed.append(i)
        else:
            combined_sim = query_sim

        # Divide video into intervals, each split point is a probed index
        intervals = []
        if not probed_indices:
            intervals.append([0, total_frames-1])
        else:
            probed_indices = sorted(probed_indices)
            if probed_indices[0] > 0:
                intervals.append([0, probed_indices[0]])
            for i in range(len(probed_indices) - 1):
                intervals.append([probed_indices[i], probed_indices[i + 1]])
            if probed_indices[-1] < total_frames - 1:
                intervals.append([probed_indices[-1], total_frames - 1])

        valid_intervals = [(start, end) for start, end in intervals if end > start + 1] # At least one frame between the probed indices

        if not valid_intervals:
            return [], analyze_sim, [], False, [], []

        all_scores = []
        for start, end in valid_intervals:
            length = float(end - start)
            explored_count = sum(1 for idx in range(start, end)
                                 if idx in probed_indices)
            exploration_ratio = explored_count / length if length > 0 else 1.0
            exploration_bonus = 1.0 + (3.0 / (1 + np.exp(10 * (exploration_ratio - 0.7)))) # Higher if exploration ratio is lower
            if length > 2:
                interval_sim = combined_sim[start:end]
                # 2. Calculate Relevance (R)
                relevance = np.nanmean(interval_sim) + (
                            np.nanmean(combined_sim[start]) + np.nanmean(combined_sim[end])) / 6
                non_nan_sim = interval_sim[~np.isnan(interval_sim)]
                # 3.b. Check if there are enough valid points to calculate change
                if len(non_nan_sim) < 2:
                    complexity = 0.0
                else:
                    total_variation = np.sum(np.abs(np.diff(non_nan_sim)))
                    complexity = total_variation / (length - 1.0)
                # 4. Assemble the RCL Score
                # Bonus from Complexity
                complexity_bonus = 1.0 + weights['complexity'] * complexity
                # Bonus from Length (log-scaled for diminishing returns)
                length_bonus = 1.0 + weights['length'] * np.log(length)
                # Final multiplicative score
                score = relevance * complexity_bonus * length_bonus * exploration_bonus
            else:
                score = 0.01
            all_scores.append(score)

        scores = np.array(all_scores)
        sorted_interval_indices = np.argsort(scores)[::-1]

        all_possible_candidates = []
        for interval_idx in sorted_interval_indices:
            start, end = valid_intervals[int(interval_idx)]
            all_possible_candidates.append(start)
            all_possible_candidates.append(end)
        all_possible_candidates = sorted(set(all_possible_candidates))

        if not all_possible_candidates:
            return [], analyze_sim, [], False, [], []

        N_candidate = max(self.adaptive_budget // self.max_iteration, self.N_candidate)

        initial_candidates = all_possible_candidates[:N_candidate]
        frames_needed_analyze = [f for f in initial_candidates if f not in already_analyzed]

        vlm_responses_all = []
        usage = []
        if len(frames_needed_analyze) > 0:

            analyzed_scores, vlm_responses, vlm_usage = self.analyze_frames_with_query(
                frames_needed_analyze,
                query=question,
                sub_batch_size=min(len(frames_needed_analyze), self.sub_batch)
            )

            for i, idx in enumerate(frames_needed_analyze):
                analyze_sim[idx] = analyzed_scores[i]
                combined_sim[idx] = combined_sim[idx] + analyzed_scores[i] / 4.0

            vlm_responses_all.extend(vlm_responses)

            usage.extend(vlm_usage)

        final_candidates = []
        final_scores = []
        neutral_candidates = []
        low_score_indices = []

        for idx in initial_candidates:
            if not np.isnan(analyze_sim[idx]) and analyze_sim[idx] > self.low_score_threshold + 1:   # 3 is neutral, unsure.
                final_candidates.append(idx)
                final_scores.append(analyze_sim[idx])
            elif not np.isnan(analyze_sim[idx]) and analyze_sim[idx] == self.low_score_threshold + 1:
                neutral_candidates.append(idx)
            else:
                low_score_indices.append(idx)

        if len(final_candidates) > (self.adaptive_budget * 2):
            return [], analyze_sim, final_candidates, True, vlm_responses_all, usage  # early stop

        sampled_indices = list(final_candidates)

        high_score_ratio = len(final_candidates) / (self.adaptive_budget * 2)

        if neutral_candidates:
            neutral_sorted = sorted(neutral_candidates,
                                    key=lambda idx: combined_sim[idx],
                                    reverse=True)

            if high_score_ratio < 0.5:
                sampled_indices.extend(neutral_sorted)
            else:
                top_neutral_count = max(len(neutral_sorted) // 2, self.adaptive_budget // 4)
                sampled_indices.extend(neutral_sorted[:top_neutral_count])

        current_coverage = len(sampled_indices) / (self.adaptive_budget * 2)

        if low_score_indices:
            low_sorted = sorted(low_score_indices,
                                key=lambda idx: combined_sim[idx],
                                reverse=True)

            if current_coverage < 0.5 and iteration <= 3:
                explore_count = min(len(low_sorted)//2, self.adaptive_budget // 2)
            elif high_score_ratio > 0.8:
                explore_count = min(2, len(low_sorted)//2)
            else:
                explore_count = min(
                    len(low_sorted) // 3,
                    max(self.adaptive_budget // 6, 4)
                )

            sampled_indices.extend(low_sorted[:explore_count])

        if not sampled_indices:
            all_available = sorted(
                list(range(len(combined_sim))),
                key=lambda idx: combined_sim[idx] if not np.isnan(combined_sim[idx]) else -1,
                reverse=True
            )
            min_batch = max(self.adaptive_budget // self.max_iteration, self.N_candidate // 2, 8)
            sampled_indices = all_available[:min_batch]

        temp_analyze_sim = np.full_like(analyze_sim, np.nan, dtype=float)
        log_budget_factor = np.log2(max(8, self.adaptive_budget)) / np.log2(8)  # 1.0 for budget=8, 4.0 for budget=128

        base_samples = int(8 * log_budget_factor)  # 8-32
        if len(sampled_indices) > 0:
            peak_samples = len(sampled_indices) * (2 + log_budget_factor * 0.5)
            sample_budget = int((base_samples + peak_samples) / 2)
        else:
            sample_budget = base_samples

        sample_budget = int(sample_budget * (1.3 - iteration * 0.1))

        sample_budget = max(8, min(sample_budget, self.adaptive_budget))

        for idx in sampled_indices:
            score = analyze_sim[idx]
            if np.isnan(query_sim[idx]):
                temp_analyze_sim[idx] = score
                # print(f"caution! video {len(query_sim)} {query} query_sim[{idx}] is NaN, this should not happen in HISA logic")
            else:
                temp_analyze_sim[idx] = score * 3 / 5 + np.nansum(query_sim[idx])

        new_sampled_indices = self.sample_logic(temp_analyze_sim,
                                           sample_budget,
                                           min_frame_length=self.min_frame_distance,
                                           HIGH_SIM_THRESHOLD=2)

        return new_sampled_indices, analyze_sim, sampled_indices, False, vlm_responses_all, usage


    def sample_logic(self, sims, budget, min_frame_length=4, HIGH_SIM_THRESHOLD=0.6, GROWTH_FACTOR=1.5):
        """
        Samples frames by sequentially processing each side and rolling over any unused budget.
        """

        # --- Initial Setup ---
        if budget % 2 == 1:
            budget -= 1
        if budget <= 0:
            return []

        total_frames = len(sims)
        original_indices = np.where(~np.isnan(sims))[0]
        if not original_indices.any():
            return []

        max_support_frames = budget // 2
        all_peaks = sorted([(sims[i], i) for i in original_indices], key=lambda x: x[0], reverse=True)
        sorted_indices = sorted(original_indices) # FIX: Use sorted indices for neighbor search

        # --- Filter for Qualified Peaks ---
        qualified_peaks = [p for p in all_peaks if p[0] >= HIGH_SIM_THRESHOLD]
        if len(qualified_peaks) <= max_support_frames // 3:
            candidate_frame_indices = [p[1] for p in qualified_peaks] + [p[1] for p in all_peaks[len(qualified_peaks):max_support_frames+len(qualified_peaks)]]
        elif not qualified_peaks:
            candidate_frame_indices = [p[1] for p in all_peaks[:max_support_frames]]
        else:
            candidate_frame_indices = [p[1] for p in qualified_peaks[:max_support_frames]]
        if not candidate_frame_indices:
            return []
        new_sampled_frames = []
        for i, index in enumerate(candidate_frame_indices):
            # Find left and right neighbors
            current_pos = np.searchsorted(sorted_indices, index)
            left_frame = sorted_indices[current_pos - 1] if current_pos > 0 else 0
            right_frame = sorted_indices[current_pos + 1] if current_pos < len(sorted_indices) - 1 else total_frames

            # Calculate budget for this peak
            quota = (max_support_frames // len(candidate_frame_indices) + int(i < max_support_frames % len(candidate_frame_indices))) * 2
            num_samples_per_side = quota // 2

            # Define the maximum sampling offset from the center 'index'
            left_max = max(index - left_frame - min_frame_length // 2, 0) // 2
            right_max = max(right_frame - index - min_frame_length // 2, 0) // 2

            # --- Step 1: Sample the left side first ---
            left_samples = self._generate_samples(index, left_max, num_samples_per_side, True, min_frame_length, GROWTH_FACTOR)
            new_sampled_frames.extend(left_samples)

            # --- Step 2: Use the extra left quota on the other side ---
            left_shortfall = num_samples_per_side - len(left_samples)
            right_target_count = num_samples_per_side + left_shortfall

            # --- Step 3: Sample the right side with the adjusted quota ---
            if right_target_count > 0:
                right_samples = self._generate_samples(index, right_max, right_target_count, False, min_frame_length, GROWTH_FACTOR)
                new_sampled_frames.extend(right_samples)

        # Remove duplicates and sort the final list
        return list(set(new_sampled_frames))

    def _generate_samples(self, center_index, max_offset, num_to_generate, is_left, min_frame_length, growth_factor):
        """
        Helper function to generate samples for one side with an exponentially growing stride.
        """
        # Don't generate if there's no space or no samples requested
        if max_offset <= 0 or num_to_generate <= 0:
            return []

        samples = []
        # Initial stride is 5% of the available space, but not less than min_frame_length
        initial_stride = max(min_frame_length, 0.07 * max_offset)

        offset = 0.0
        current_gap = float(initial_stride)

        for _ in range(num_to_generate):
            offset += current_gap
            # Stop if we are about to sample past the max boundary
            if offset > max_offset:
                break

            pos = center_index - int(round(offset)) if is_left else center_index + int(round(offset))
            samples.append(pos)

            # The gap for the next sample grows, but never shrinks below min_frame_length
            current_gap = max(current_gap * growth_factor, min_frame_length)

        return samples


    def run(self, question:str):
        # Token tracking lists - track each request separately
        input_tokens_list = []
        output_tokens_list = []
        thoughts_tokens_list = []

        self.text_features = None

        def _add_usage(u):
            nonlocal input_tokens_list, output_tokens_list, thoughts_tokens_list
            if not u:
                return
            input_tokens_list.append(u.prompt_token_count or 0)
            output_tokens_list.append(u.candidates_token_count or 0)
            thoughts_tokens_list.append(u.thoughts_token_count or 0)

        similarities, raw_similarities, frame_indices, min_s, max_s = self.compute_video_query_similarity(self.config["video_path"], question)
        segments = self.find_relevant_segments(similarities, frame_indices, self.min_segment_frames, self.video_env.fps, self.merge_gap_seconds, self.gmm_coefficient)

        # Both endpoints inclusive
        if segments:
            event_splits = [[seg['start_frame'], seg['end_frame']] for seg in segments]
        else:
            num_segments = 4
            segment_length = self.video_env.total_frames // num_segments
            event_splits = [[i * segment_length, min((i + 1) * segment_length - 1, self.video_env.total_frames - 1)]
                            for i in range(num_segments)]

        sampled_frames_indices = self.adaptive_initial_sampling(
            event_splits,
            similarities,
            frame_indices,
            max_frames_per_event=self.max_frames_per_event,
            min_event_length=self.min_event_length,
        )

        final_frame_indices, vlm_responses, vlm_usage = self.iteration_algorithm(sampled_frames_indices, similarities, raw_similarities, frame_indices, question, min_s, max_s)

        ## Final Answer
        
        contents = []
        for i, frame_index in enumerate(final_frame_indices):
            contents.append(f"Frame {i+1}/{len(final_frame_indices)}, Timestamp: {self.video_env.get_timestamp(frame_index)}")
            transcript = self.video_env.get_transcript_at(frame_index)
            if transcript:
                contents.append(f"Transcript: {transcript}")
            frame = self.video_env.get_frame_at(frame_index)
            contents.append(frame)

        contents.append(FINAL_ANSWER_PROMPT_TEMPLATE.format(query=question))

        response = generate_with_retry(self.client, config.MODEL_NAME, contents)
        response_text = (response.text or "").strip()
        vlm_responses.append(response_text)
        vlm_usage.append(response.usage_metadata)

        for usage_metadata in vlm_usage:
            _add_usage(usage_metadata)

        token_totals = {
            "input_tokens": input_tokens_list,
            "output_tokens": output_tokens_list,
            "thoughts_tokens": thoughts_tokens_list,
        }

        return vlm_responses, token_totals
        

def run_evaluation(
    dataset_config: DatasetConfig,
    output_dir: Path,
    api_key: str
):
    client = genai.Client(
          api_key=api_key,
          http_options={"api_version": "v1alpha"},
    )

    clip_components = initialize_clip_model()
    clip_components[0].eval()
    
    cache_dir = dataset_config.video_dir.parent / "air_cache"

    def process_sample(sample: Dict, video_path: Path, asr_dir: Path, question: str) -> Dict:
        video_id   = sample["video_id"]
        sample_key = sample["key"]
        is_na      = sample.get("is_na_task", False)

        asr_path: Path = asr_dir / f"{video_id}.json" if asr_dir else None

        try:
            agent_config = {
                "video_path": video_path, "api_key": api_key,
                "asr_path": asr_path
            }
            agent = AIR(agent_config, cache_dir, clip_components, client)
            response_list, token_usage = agent.run(question)
        
            final_response = response_list[-1] if response_list else ""

            if is_na:
                predicted_num = extract_na_answer(final_response)
                gt_num = float(sample["ground_truth_text"])
                mra = compute_mra(predicted_num, gt_num) if predicted_num is not None else 0.0
                print(f"Predicted: {predicted_num}, Ground truth: {gt_num}, MRA: {mra:.3f}")
                return {
                    "key": sample_key, "video_id": video_id, "question": question,
                    "correct_answer": gt_num, "predicted_answer": predicted_num,
                    "correct": mra, "is_na_task": True,
                    "question_type": sample["question_type"],
                    "response": response_list, "token_usage": token_usage, "fps": agent.video_env.fps,
                }

            correct_answer = sample["answer_id"]
            predicted_answer = extract_answer(final_response)
            if predicted_answer == -1:
                print(f"Model gave an invalid answer: {final_response}")
            else:
                print(f"Answer: {predicted_answer}")

            correct = float(predicted_answer == correct_answer)
            print(f"Correct: {correct}")
            return {
                "key": sample_key, "video_id": video_id, "question": question,
                "correct_answer": correct_answer, "predicted_answer": predicted_answer,
                "correct": correct, "question_type": sample["question_type"],
                "response": response_list,
                "token_usage": token_usage, "fps": agent.video_env.fps,
            }
        except Exception as e:
            print(f"Error processing {video_id}: {e}")
            import traceback
            traceback.print_exc()
            return {
                "key": sample_key, "video_id": video_id,
                "correct_answer": sample.get("answer_id", sample.get("ground_truth_text", -1)),
                "predicted_answer": -1, "correct": 0.0, "error": str(e),
            }

    run_evaluation_without_timestamps(
        dataset_config=dataset_config,
        output_dir=output_dir,
        process_sample_fn=process_sample,
        model_name=config.MODEL_NAME
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minerva_folder", type=str, default=None, help="Path to Minerva dataset root folder")
    parser.add_argument("--lvbench_folder", type=str, default=None, help="Path to LVBench dataset root folder")
    parser.add_argument("--vsibench_folder", type=str, default=None, help="Path to VSIBench dataset root folder")
    parser.add_argument("--egoschema_folder", type=str, default=None, help="Path to EgoSchema dataset root folder")
    parser.add_argument("--result_dir", type=str, default=None, help="Path to directory where outputs should be stored")
    args = parser.parse_args()

    if args.minerva_folder:
        cfg = minerva_config(Path(args.minerva_folder))
    elif args.lvbench_folder:
        cfg = lvbench_config(Path(args.lvbench_folder))
    elif args.vsibench_folder:
        cfg = vsibench_config(Path(args.vsibench_folder))
    elif args.egoschema_folder:
        cfg = egoschema_config(Path(args.egoschema_folder))
    else:
        raise ValueError("Provide --minerva_folder, --lvbench_folder, --vsibench_folder, or --egoschema_folder.")


    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable not set.")
        sys.exit(1)


    run_evaluation(
        dataset_config=cfg, output_dir=Path(args.result_dir) if args.result_dir else None, api_key=api_key
    )

    


if __name__ == "__main__":
    main()
