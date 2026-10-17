from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from decord import VideoReader, cpu
from google import genai
from PIL import Image

from ..gemini_utils import generate_with_retry, pil_to_jpeg_part
from ..video_utils import format_timestamp, load_transcript
from . import config
from .eva_clip_utils import get_image_embeddings

@dataclass
class TreeNode:
    node_id: str
    level: int
    member_positions: List[int]
    representative_position: int
    representative_frame_idx: int
    relevance: int = 1
    children: List["TreeNode"] = field(default_factory=list)


class VideoTree:
    """
    Query-adaptive tree-based long-video reasoner.

    Steps:
    1) Adaptive breadth expansion (cluster -> caption -> relevance score)
    2) Relevance-guided depth expansion (expand medium/high-relevance clusters)
    3) LLM reasoning with captions from selected tree nodes
    """

    def __init__(
        self,
        video_path: Path,
        asr_dir: Path,
        cache_dir: Optional[Path] = None,
    ):
        self.video_path = Path(video_path)
        self.asr_dir = Path(asr_dir) if asr_dir is not None else None
        self.video_id = self.video_path.stem
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

        api_key = os.environ.get("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key)

        self.token_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "thoughts_tokens": 0,
        }

    def _log(self, msg: str):
        print(f"[videotree] {msg}")

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------

    def _add_usage(self, usage_metadata):
        if not usage_metadata:
            return
        self.token_usage["input_tokens"] += usage_metadata.prompt_token_count or 0
        self.token_usage["output_tokens"] += usage_metadata.candidates_token_count or 0
        self.token_usage["thoughts_tokens"] += usage_metadata.thoughts_token_count or 0

    def _sample_frame_indices(self, vr: VideoReader) -> List[int]:
        total_frames = len(vr)
        if total_frames == 0:
            return []

        fps = float(vr.get_avg_fps()) if vr.get_avg_fps() else 1.0
        stride = max(1, int(round(fps / max(config.SAMPLE_FPS, 1e-6))))
        # Use total_frames - 1 as exclusive upper bound to avoid the last frame,
        # which can cause decord EOF errors on some videos when the stride lands on it.
        indices = list(range(0, total_frames - 1, stride))
        if not indices:
            indices = [0]
        return indices

    def _sample_embedding_cache_path(self) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        fps_tag = str(config.SAMPLE_FPS).replace(".", "p")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir / f"{self.video_id}_eva_clip_sampled_{fps_tag}.npz"

    def _load_or_compute_sampled_embeddings(
        self,
        vr: VideoReader,
    ) -> Tuple[np.ndarray, List[int]]:
        cache_path = self._sample_embedding_cache_path()
        if cache_path is not None and cache_path.exists():
            data = np.load(cache_path)
            embeddings = data["embeddings"]
            sampled_indices = data["sampled_indices"].tolist()
            self._log(
                f"Loaded cached sampled embeddings: {cache_path} "
                f"(frames={len(sampled_indices)}, shape={tuple(embeddings.shape)})"
            )
            return embeddings, sampled_indices

        sampled_indices = self._sample_frame_indices(vr)
        if not sampled_indices:
            raise RuntimeError(f"No sampled frames for video {self.video_id}")
        self._log(
            f"Computing sampled embeddings for video={self.video_id} "
            f"(sampled_frames={len(sampled_indices)})"
        )

        embeddings_chunks: List[np.ndarray] = []
        bsz = max(1, int(config.EMBED_BATCH_SIZE))
        for start in range(0, len(sampled_indices), bsz):
            chunk_idx = sampled_indices[start:start + bsz]
            # Fresh VideoReader per batch — decord's C++ handle accumulates
            # decoded frames in an internal cache that is never evicted until
            # the object is destroyed, causing unbounded RSS growth.
            _fresh_vr = VideoReader(str(self.video_path), ctx=cpu(0), num_threads=1)
            raw = _fresh_vr.get_batch(chunk_idx).asnumpy()
            del _fresh_vr
            images = [Image.fromarray(raw[i]).convert("RGB") for i in range(len(raw))]
            del raw
            embeddings_chunks.append(get_image_embeddings(images))
            del images

        embeddings = np.concatenate(embeddings_chunks, axis=0)

        if cache_path is not None:
            np.savez_compressed(
                cache_path,
                embeddings=embeddings.astype(np.float32),
                sampled_indices=np.asarray(sampled_indices, dtype=np.int32),
            )
            self._log(f"Saved sampled embeddings cache: {cache_path}")

        return embeddings, sampled_indices

    def _pairwise_cosine(self, data1: torch.Tensor, data2: torch.Tensor, device: torch.device) -> torch.Tensor:
        # Same formulation as VideoTree repo's kmeans_pytorch/pairwise_cosine.
        data1, data2 = data1.to(device), data2.to(device)
        A = data1.unsqueeze(dim=1)
        B = data2.unsqueeze(dim=0)
        A_normalized = A / A.norm(dim=-1, keepdim=True)
        B_normalized = B / B.norm(dim=-1, keepdim=True)
        cosine = A_normalized * B_normalized
        cosine_dis = 1 - cosine.sum(dim=-1).squeeze()
        return cosine_dis

    def _kmeans_initialize(self, X: torch.Tensor, num_clusters: int) -> torch.Tensor:
        # Same default behavior as VideoTree repo's kmeans_pytorch/initialize with seed=None.
        num_samples = len(X)
        indices = np.random.choice(num_samples, num_clusters, replace=False)
        initial_state = X[indices]
        return initial_state

    def _kmeans_cosine(self, x: np.ndarray, k: int, iter_limit: int = 15) -> Tuple[np.ndarray, np.ndarray]:
        """
        Cosine k-means aligned with VideoTree's kmeans_pytorch implementation.
        Returns labels and centers as numpy arrays.
        """
        n = x.shape[0]
        if n == 0:
            raise ValueError("Empty feature matrix")
        k = max(1, min(int(k), n))

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        X = torch.from_numpy(x.astype(np.float32, copy=False)).float().to(device)
        initial_state = self._kmeans_initialize(X, k).to(device)
        tol = 1e-4
        iteration = 0
        while True:
            dis = self._pairwise_cosine(X, initial_state, device=device)
            choice_cluster = torch.argmin(dis, dim=1)
            initial_state_pre = initial_state.clone()

            for index in range(k):
                selected = torch.nonzero(choice_cluster == index).reshape(-1).to(device)
                selected = torch.index_select(X, 0, selected)
                if selected.shape[0] == 0:
                    selected = X[torch.randint(len(X), (1,), device=device)]
                initial_state[index] = selected.mean(dim=0)

            center_shift = torch.sum(
                torch.sqrt(torch.sum((initial_state - initial_state_pre) ** 2, dim=1))
            )
            iteration += 1

            if center_shift ** 2 < tol:
                break
            if iter_limit != 0 and iteration >= iter_limit:
                break

        return (
            choice_cluster.detach().cpu().numpy().astype(np.int32),
            initial_state.detach().cpu().numpy().astype(np.float32),
        )

    def _representative_position(
        self,
        all_emb: np.ndarray,
        member_positions: List[int],
        center_vec: np.ndarray,
    ) -> int:
        members = np.asarray(member_positions, dtype=np.int32)
        distances = np.linalg.norm(all_emb[members] - center_vec[None, :], axis=1)
        return int(members[int(np.argmin(distances))])

    def _extract_json_blob(self, text: str) -> Optional[str]:
        if not text:
            return None
        
        decoder = json.JSONDecoder()
        for m in re.finditer(r"[\{\[]", text):
            start = m.start()
            try:
                parsed, end = decoder.raw_decode(text[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, (dict, list)):
                return text[start:start + end].strip()
        return None

    def _safe_json_loads(self, text: str):
        blob = self._extract_json_blob(text)
        if not blob:
            return None
        return json.loads(blob)

    # ------------------------------------------------------------------
    # Captioning and LLM parsing
    # ------------------------------------------------------------------

    def _caption_frame_chunk(
        self,
        vr: VideoReader,
        frame_indices: List[int],
        question: str,
    ) -> Dict[int, str]:
        print(f"Frames to caption: {frame_indices}")

        fps = float(vr.get_avg_fps()) if vr.get_avg_fps() else 1.0
        out: Dict[int, str] = {}
        remaining = list(frame_indices)

        for attempt in range(5):
            indices_str = ", ".join(str(i) for i in remaining)
            prompt = (
                "You are a precise video captioner.\n"
                "You will receive multiple frames and their frame indices from one video.\n"
                "Question context:\n"
                f"{question}\n\n"
                f"You MUST caption ALL of the following frame indices exactly once: [{indices_str}]\n"
                "Do NOT skip any frame index. Do NOT duplicate any frame index.\n"
                "For each frame, output one concise sentence describing visible actions/objects relevant to the question.\n"
                "Return ONLY a JSON array with exactly one object per frame in this schema:\n"
                '[{"frame_idx": 123, "caption": "..."}, ...]\n'
                "Always use exactly the keynames \"caption\" and \"frame_idx\". No markdown, no extra keys."
            )

            contents: List = [prompt]
            # Use a short-lived VideoReader for caption chunks. Decord can retain
            # decoded random-access frames on the reader handle until destruction.
            _fresh_vr = VideoReader(str(self.video_path), ctx=cpu(0), num_threads=1)
            try:
                for idx in remaining:
                    img = Image.fromarray(_fresh_vr[idx].asnumpy()).convert("RGB")
                    ts = format_timestamp(idx / fps)
                    contents.append(f"[FRAME t={ts}, idx={idx}]")
                    contents.append(
                        pil_to_jpeg_part(
                            img,
                            max_width=None,
                            quality=config.JPEG_QUALITY,
                        )
                    )
                    del img
            finally:
                del _fresh_vr

            response = generate_with_retry(
                self.client,
                config.GEMINI_VLM_MODEL_NAME,
                contents,
                temperature=config.TEMPERATURE,
                thinking_budget=config.GEMINI_THINKING_BUDGET,
            )
            self._add_usage(getattr(response, "usage_metadata", None))
            text = response.text or ""
            print(text)
            del contents

            parsed = self._safe_json_loads(text)
            if isinstance(parsed, list):
                for item in parsed:
                    if not isinstance(item, dict) or "frame_idx" not in item:
                        continue
                    caption_value = next((v for k, v in item.items() if k != "frame_idx" and isinstance(v, str)), None)
                    if not caption_value:
                        continue
                    frame_idx = int(item["frame_idx"])
                    caption = caption_value.strip()
                    if caption:
                        out[frame_idx] = caption

            remaining = [idx for idx in frame_indices if idx not in out]
            if not remaining:
                break
            print(f"⚠️ Missing captions for frames {remaining}, retrying (attempt {attempt + 1}/3)...")

        if remaining:
            print(f"⚠️ Could not get captions for frames {remaining} after 3 attempts, skipping.")

        return out

    def _caption_frames(
        self,
        vr: VideoReader,
        frame_indices: List[int],
        question: str,
        existing: Optional[Dict[int, str]] = None,
    ) -> Dict[int, str]:

        cache = {} if existing is None else dict(existing)
        need = [idx for idx in frame_indices if idx not in cache]

        print(need)
        if not need:
            return cache

        chunk = max(1, int(config.CAPTION_CHUNK_SIZE))
        for start in range(0, len(need), chunk):
            part = need[start:start + chunk]
            cache.update(self._caption_frame_chunk(vr, part, question))

        print(cache)
        return cache

    def _parse_relevance_response(
        self,
        text: str,
        num_items: int,
    ) -> Tuple[List[int], Optional[str], Optional[int]]:
        parsed = self._safe_json_loads(text)
        prediction: Optional[str] = None
        confidence: Optional[int] = None

        relevance: List[int] = []
        if isinstance(parsed, dict):
            pred = parsed.get("prediction")
            if isinstance(pred, str):
                prediction = pred.strip().upper()[:1]

            conf = parsed.get("confidence")
            try:
                confidence = int(conf)
            except Exception:
                confidence = None

            rel = parsed.get("frame_relevance", parsed.get("relevance_scores"))
            if isinstance(rel, list):
                for v in rel:
                    try:
                        score = int(v)
                    except Exception:
                        score = 1
                    relevance.append(max(1, min(3, score)))

        if not relevance:
            m = re.search(r"frame relevance\s*:\s*\[([0-9,\s]+)\]", text, flags=re.IGNORECASE)
            if m:
                relevance = [max(1, min(3, int(v))) for v in re.findall(r"\d+", m.group(1))]

        if len(relevance) < num_items:
            raise ValueError(f"Not enough relevance scores in response: {text}")
        relevance = relevance[:num_items]

        return relevance, prediction, confidence

    def _parse_final_choice_and_reasoning(self, text: str, is_na: bool = False) -> Tuple[int | str, str, Optional[int]]:
        def _parse_prediction(value: str) -> int | float | str | None:
            s = str(value).strip()
            if is_na:
                # Numeric answer tasks should parse only standalone numbers.
                m = re.fullmatch(r"-?\d+\.\d+", s)
                if m:
                    return float(s)
                m = re.fullmatch(r"-?\d+", s)
                if m:
                    return float(s)
                return None
            # MCA: accept a standalone option id, or a leading option id with
            # answer text like "(2) King of Hearts" / "A. King of Hearts".
            m = re.match(r"^\(?\s*([A-Ea-e0-4])\s*\)?(?:$|[\):\-\s]|\.(?!\d))", s)
            if not m:
                return None
            token = m.group(1).upper()
            if token.isdigit():
                return int(token)
            return token

        # Primary path: parse the JSON format requested in prompt.
        parsed = self._safe_json_loads(text)
        if isinstance(parsed, dict):
            pred = _parse_prediction(parsed.get("prediction", ""))
            explanation = str(parsed.get("explanation", text)).strip()
            conf_raw = parsed.get("confidence")
            try:
                confidence = int(conf_raw) if conf_raw is not None else None
            except Exception:
                confidence = None
            if pred is not None:
                return pred, explanation, confidence

        # Minimal fallback if model returns plain text like "prediction: A".
        m = re.search(r"prediction\s*:\s*(\(?\s*[A-E0-4]\s*\)?(?:$|[\):\-\s]|\.(?!\d)))", text, flags=re.IGNORECASE)
        if m:
            pred = _parse_prediction(m.group(1))
            conf_m = re.search(r"confidence\s*:\s*(\d+)", text, flags=re.IGNORECASE)
            confidence = int(conf_m.group(1)) if conf_m else None
            if pred is not None:
                return pred, text.strip(), confidence

        return -1, text.strip(), None

    # ------------------------------------------------------------------
    # VideoTree algorithm
    # ------------------------------------------------------------------

    def _build_root_nodes(
        self,
        labels: np.ndarray,
        centers: np.ndarray,
        sampled_embeddings: np.ndarray,
        sampled_indices: List[int],
    ) -> List[TreeNode]:
        roots: List[TreeNode] = []
        for cid in range(int(centers.shape[0])):
            members = np.where(labels == cid)[0].tolist()
            if not members:
                continue
            rep_pos = self._representative_position(sampled_embeddings, members, centers[cid])
            roots.append(
                TreeNode(
                    node_id=f"root_{cid}",
                    level=1,
                    member_positions=members,
                    representative_position=rep_pos,
                    representative_frame_idx=int(sampled_indices[rep_pos]),
                )
            )
        roots.sort(key=lambda n: n.representative_frame_idx)
        return roots

    def _expand_children_kmeans(
        self,
        parent: TreeNode,
        sampled_embeddings: np.ndarray,
        sampled_indices: List[int],
        level: int,
        child_prefix: str,
    ) -> List[TreeNode]:
        members = parent.member_positions
        if len(members) <= 1:
            return []

        x = sampled_embeddings[np.asarray(members, dtype=np.int32)]
        k = min(max(1, int(config.BRANCH_WIDTH)), len(members))
        labels_sub, centers_sub = self._kmeans_cosine(x, k)

        children: List[TreeNode] = []
        for sid in range(k):
            local_members = np.where(labels_sub == sid)[0].tolist()
            if not local_members:
                continue

            global_members = [members[i] for i in local_members]
            rep_pos = self._representative_position(
                sampled_embeddings,
                global_members,
                centers_sub[sid],
            )
            children.append(
                TreeNode(
                    node_id=f"{child_prefix}_{sid}",
                    level=level,
                    member_positions=global_members,
                    representative_position=rep_pos,
                    representative_frame_idx=int(sampled_indices[rep_pos]),
                    relevance=parent.relevance,
                )
            )
        children.sort(key=lambda n: n.representative_frame_idx)
        return children

    def _collect_node_frames(self, roots: List[TreeNode]) -> List[int]:
        selected: List[int] = []

        def dfs(node: TreeNode):
            selected.append(node.representative_frame_idx)
            for child in node.children:
                dfs(child)

        for root in roots:
            dfs(root)

        return sorted(set(selected))

    def _relevance_scoring(
        self,
        question: str,
        captions_by_frame: Dict[int, str],
        ordered_frames: List[int],
        fps: float,
        transcript: str,
    ) -> Tuple[List[int], Optional[str], Optional[int], str]:
        caption_lines = []
        print(ordered_frames)
        for i, fidx in enumerate(ordered_frames, start=1):
            ts = format_timestamp(fidx / fps)
            caption_lines.append(f"{i}. [t={ts}, frame_idx={fidx}] {captions_by_frame[fidx]}")

        prompt = (
            "You are presented with a textual description of a video clip. "
            "It consists of N frame captions sparsely sampled from the video. "
            "The ultimate goal is to answer a question related to this video.\n\n"
            "It is crucial that you imagine the visual scene as vividly as possible to enhance the accuracy of your response. "
            "After selecting your answer, rate your confidence level in this choice on a scale from 1 to 100, "
            "where 1 indicates low confidence and 100 signifies high confidence. "
            "Please provide a concise one-sentence explanation for your chosen answer. "
            "If you are uncertain, select the option (or answer) that seems closest to being correct.\n\n"
            "Meanwhile, provide a relevance score for each frame caption to evaluate its relevance to the query-answering process. "
            "The score must be one of {1, 2, 3}, where 1 indicates low relevance and 3 indicates high relevance. "
            "Return exactly one relevance score per frame caption, in the same order as listed.\n\n"
            "If answer options are provided in the question, use the corresponding option identifier as prediction "
            "(for example A/B/C... or a numeric id). If no explicit options are provided, output a short best-answer text. Never output null/unknown/N/A/-1; make your best plausible estimate if an exact answer is impossible.\n\n"
            "Description:\n"
            + "\n".join(caption_lines)
            + "\n\n###\n\n"
            + f"Transcript snippets:\n{transcript}\n\n###\n\n"
            + f"Question:\n{question}\n\n###\n\n"
            + "Return ONLY JSON in this format:\n"
            + '{'
            + '"prediction": "...", '
            + '"explanation": "...", '
            + '"confidence": 1, '
            + '"frame_relevance": [1, 2, 3]'
            + '}'
        )

        response = generate_with_retry(
            self.client,
            config.GEMINI_VLM_MODEL_NAME,
            [prompt],
            temperature=config.TEMPERATURE,
            thinking_budget=config.GEMINI_THINKING_BUDGET,
        )
        self._add_usage(getattr(response, "usage_metadata", None))
        text = response.text or ""
        relevance, prediction, confidence = self._parse_relevance_response(text, len(ordered_frames))
        return relevance, prediction, confidence, text

    def _final_reasoning(
        self,
        question: str,
        captions_by_frame: Dict[int, str],
        selected_frames: List[int],
        fps: float,
        transcript: str,
        is_na: bool = False,
    ) -> Tuple[int | str, str, Optional[int], str]:
        lines = []
        for idx in selected_frames:
            ts = format_timestamp(idx / fps)
            lines.append(f"[t={ts}, frame_idx={idx}] {captions_by_frame[idx]}")

        prompt = (
            "You are given a query-adaptive, coarse-to-fine set of frame captions from a long video.\n"
            "Use them to answer the question as accurately as possible.\n\n"
            f"Transcript snippets:\n{transcript}\n\n"
            "Frame captions in temporal order:\n"
            + "\n".join(lines)
            + "\n\nQuestion:\n"
            + question
            + "\n\nIf answer options are provided in the question, use the corresponding option identifier "
              "(for example A/B/C... or a numeric id) as prediction. "
              "If the question requires a numeric answer, output only the number (e.g. 3.5) as prediction. Never output null/unknown/N/A/-1; make your best plausible estimate if an exact answer is impossible.\n\n"
            + "Return ONLY JSON with keys:\n"
            '{'
            '"prediction": "best numeric answer (only if question does not provide any options) or option identifier", '
            '"explanation": "brief reasoning", '
            '"confidence": 1-100'
            '}'
        )

        response = generate_with_retry(
            self.client,
            config.GEMINI_VLM_MODEL_NAME,
            [prompt],
            temperature=config.TEMPERATURE,
            thinking_budget=config.GEMINI_THINKING_BUDGET
        )
        self._add_usage(getattr(response, "usage_metadata", None))
        raw_text = response.text or ""
        pred, reasoning, confidence = self._parse_final_choice_and_reasoning(raw_text, is_na=is_na)
        return pred, reasoning, confidence, raw_text

    def run(self, question: str, is_na: bool = False):
        vr = VideoReader(str(self.video_path), ctx=cpu(0), num_threads=1)
        if len(vr) == 0:
            raise RuntimeError(f"Empty video: {self.video_path}")

        fps = float(vr.get_avg_fps()) if vr.get_avg_fps() else 1.0
        self._log(f"Start run video={self.video_id}, total_frames={len(vr)}, fps={fps:.3f}")
        sampled_embeddings, sampled_indices = self._load_or_compute_sampled_embeddings(vr)
        sampled_embeddings = sampled_embeddings.astype(np.float32, copy=False)
        self._log(f"Sampled embedding matrix ready: shape={tuple(sampled_embeddings.shape)}")

        trajectory: List[Dict] = []
        caption_cache: Dict[int, str] = {}

        # ---------------- Adaptive breadth expansion ----------------
        k = max(1, int(config.INIT_CLUSTER_NUM))
        roots: List[TreeNode] = []

        while True:
            k_eff = min(k, len(sampled_indices))
            self._log(f"Breadth expansion with k={k_eff}")
            labels, centers = self._kmeans_cosine(sampled_embeddings, k_eff)
            roots = self._build_root_nodes(labels, centers, sampled_embeddings, sampled_indices)
            self._log(f"Root nodes built: {len(roots)}")

            root_frames = [n.representative_frame_idx for n in roots]
            caption_cache = self._caption_frames(vr, root_frames, question, existing=caption_cache)

            root_timestamps = [idx / fps for idx in root_frames]
            breadth_transcript = load_transcript(self.asr_dir, self.video_id, root_timestamps)
            relevance, pred_letter, conf_score, relevance_raw = self._relevance_scoring(
                question,
                caption_cache,
                root_frames,
                fps,
                breadth_transcript,
            )

            for node, score in zip(roots, relevance):
                node.relevance = score

            high_frames = [fidx for fidx, score in zip(root_frames, relevance) if score == 3]
            high_count = len(high_frames)
            self._log(
                f"Relevance scored: high={high_count}, "
                f"threshold={int(config.RELEVANCE_HIGH_COUNT_THRESHOLD)}, "
                f"high_frames={high_frames}"
            )
            trajectory.append(
                {
                    "stage": "breadth_expansion",
                    "k": int(k_eff),
                    "root_frame_indices": root_frames,
                    "root_relevance": relevance,
                    "high_relevance_count": int(high_count),
                    "high_relevance_frame_indices": high_frames,
                    "prediction_letter": pred_letter,
                    "confidence": conf_score,
                    "raw_response": relevance_raw,
                }
            )

            enough = high_count >= int(config.RELEVANCE_HIGH_COUNT_THRESHOLD)
            reached_max = k_eff >= int(config.MAX_BREADTH) or k_eff >= len(sampled_indices)
            if enough or reached_max:
                reason = "enough high-relevance roots" if enough else "reached max breadth/sample count"
                self._log(f"Stopping breadth expansion ({reason})")
                break
            k = min(int(config.MAX_BREADTH), k_eff * 2)
            if k <= k_eff:
                self._log("Stopping breadth expansion (k did not increase).")
                break

        # ---------------- Relevance-guided depth expansion ----------------
        self._log("Starting relevance-guided depth expansion")
        for root in roots:
            if root.relevance <= 1:
                continue

            children = self._expand_children_kmeans(
                root,
                sampled_embeddings,
                sampled_indices,
                level=2,
                child_prefix=root.node_id,
            )
            root.children = children
            self._log(
                f"Expanded {root.node_id} (relevance={root.relevance}) -> "
                f"{len(root.children)} children"
            )

            if root.relevance == 3 and int(config.MAX_DEPTH) >= 3:
                for child in root.children:
                    grandchildren = self._expand_children_kmeans(
                        child,
                        sampled_embeddings,
                        sampled_indices,
                        level=3,
                        child_prefix=child.node_id,
                    )
                    child.children = grandchildren
                    self._log(f"Expanded {child.node_id} -> {len(child.children)} grandchildren")

        trajectory.append(
            {
                "stage": "depth_expansion",
                "roots": [
                    {
                        "node_id": r.node_id,
                        "frame_idx": r.representative_frame_idx,
                        "relevance": r.relevance,
                        "num_children": len(r.children),
                        "num_grandchildren": sum(len(c.children) for c in r.children),
                    }
                    for r in roots
                ],
            }
        )

        # ---------------- LLM reasoning ----------------
        selected_frames = self._collect_node_frames(roots)
        self._log(f"Final reasoning frame set size: {len(selected_frames)}")
        caption_cache = self._caption_frames(vr, selected_frames, question, existing=caption_cache)
        selected_timestamps = [idx / fps for idx in selected_frames]
        final_transcript = load_transcript(self.asr_dir, self.video_id, selected_timestamps)

        final_pred, reasoning, final_confidence, raw_reasoning = self._final_reasoning(
            question,
            caption_cache,
            selected_frames,
            fps,
            final_transcript,
            is_na=is_na,
        )

        trajectory.append(
            {
                "stage": "final_reasoning",
                "selected_frame_indices": selected_frames,
                "num_selected_frames": len(selected_frames),
                "confidence": final_confidence,
                "raw_response": raw_reasoning,
            }
        )

        frames_observed = sorted(selected_timestamps)
        self._log(f"Final response={final_pred}, confidence={final_confidence}")

        return {
            "final_response": final_pred,
            "reasoning": reasoning,
            "confidence": final_confidence,
            "token_usage": self.token_usage,
            "trajectory": trajectory,
            "frames_observed": frames_observed,
        }
