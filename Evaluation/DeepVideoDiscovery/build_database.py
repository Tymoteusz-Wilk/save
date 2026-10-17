import json
import multiprocessing
import os
from typing import Annotated as A

import cv2
import numpy as np
from nano_vectordb import NanoVectorDB
from tqdm import tqdm
from google import genai
from google.genai import types

from . import config 
from .func_call_schema import doc as D
from ..gemini_utils import generate_with_retry

def frame_inspect_tool(
    database: A[NanoVectorDB, D("The database containing video metadata. Must be an instance of NanoVectorDB.")], 
    question: A[str, D("The specific detailed question to ask about the video content during the specified time ranges. No need to add time ranges in the question.")], 
    time_ranges_hhmmss: A[list[tuple], D("A list of tuples containing start and end times in HH:MM:SS format. If the time range is longer than 50 seconds, the function samples 50 evenly distributed frames.  Otherwise, it uses all frames within the specified range.")], 
) -> str:
    """
    Extract video frames based on time ranges and ask Gemini a detailed question about them.
    Returns:
        str: The model's response to the question. If no relevant content is found within the time range,
             returns an error message: "Error: Cannot find corresponding result in the given time range."
    """
    assert isinstance(database, NanoVectorDB), "Database must be an instance of NanoVectorDB"
    video_length_secs = convert_hhmmss_to_seconds(database.get_additional_data()['video_length'])
    video_meta = database.get_additional_data()
    
    # Get video path from database
    video_file = video_meta.get('video_path')
    if not video_file or not os.path.exists(video_file):
        raise ValueError(f"Video path not found in database or file does not exist: {video_file}")
    
    time_ranges_secs = []
    for time_range in time_ranges_hhmmss:
        start_secs = convert_hhmmss_to_seconds(time_range[0])
        end_secs = convert_hhmmss_to_seconds(time_range[1])
        if start_secs > video_length_secs:
            raise ValueError(f"One of start time {time_range[0]} exceeds video length {video_length_secs}")
        end_secs = min(end_secs, video_length_secs)
        time_ranges_secs.append((start_secs, end_secs))

    time_ranges_secs.sort(key=lambda x: x[0])  # Sort by start time
    # Calculate total time across all ranges
    total_time = sum(end - start for start, end in time_ranges_secs)
    
    # Maximum number of timepoints to sample
    max_timepoints = config.FRAME_INSPECT_TOOL_VLM_MAX_FRAME_NUM
    timepoints = []

    assert total_time > 0 and max_timepoints > 0 

    # ① Uniformly sample on the flattened timeline
    #    endpoint=False ensures the last sample point < total_time
    offsets = np.linspace(
        0, total_time,
        num=max_timepoints,
        endpoint=False,
        dtype=float
    )

    # ② Calculate prefix sums for each segment, used to map offsets back to actual timestamps
    prefix_len = []          # (cumulative length, segment start, segment length)
    acc = 0
    for start, end in time_ranges_secs:
        seg_len   = end - start
        prefix_len.append((acc, start, seg_len))
        acc += seg_len

    # ③ Complete the mapping
    for off in offsets:
        for base, seg_start, seg_len in prefix_len:
            if off < base + seg_len:   # Find the corresponding segment
                timepoints.append(seg_start + (off - base))
                break
    
    # ④ Extract frames from video
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_file}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  
    if not np.isfinite(source_fps) or source_fps <= 0:
        cap.release()
        raise ValueError(
            f"Invalid source FPS {source_fps!r} for video: {video_file}"
        )
  
    if source_frame_count <= 0:
        cap.release()
        raise ValueError(
            f"Invalid source frame count {source_frame_count} "
            f"for video: {video_file}"
        )
    
    frames_data = []
    max_frame_idx = source_frame_count - 1

    inspection_fps = config.VIDEO_FPS

    inspection_frame_indices = sorted({
        max(int(round(ts * inspection_fps)), 0)
        for ts in timepoints
    })[:max_timepoints]

    source_frame_indices = sorted({
        min(max(int(round((inspection_idx / inspection_fps) * source_fps)), 0), max_frame_idx) for inspection_idx in inspection_frame_indices
    })
    
    for frame_idx in source_frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            _, buffer = cv2.imencode('.jpg', frame)
            frames_data.append(buffer.tobytes())
    
    cap.release()
    
    if not frames_data:
        raise ValueError("Failed to extract any frames from the video")
    
    # Prepare prompt
    prompt = (
        "Carefully watch the video frames. Pay attention to the cause and sequence of events, "
        "the detail and movement of objects and the action and pose of persons.\n\n"
        "Based on your observations, if you find content that can answer the question. "
        "If no relevant content is found within the given time range, return: "
        "`Error: Cannot find corresponding result in the given time range.`\n\n"
        f"Question: {question}"
    )
    
    # Call Gemini API
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set")
    
    client = genai.Client(api_key=api_key)
    
    # Build multimodal content
    content_parts = [types.Part(text=prompt)]
    for frame_bytes in frames_data:
        content_parts.append(
            types.Part(
                inline_data=types.Blob(
                    mime_type="image/jpeg",
                    data=frame_bytes
                )
            )
        )
    
    response = generate_with_retry(client, config.GEMINI_VLM_MODEL_NAME, content_parts, temperature=0.1, thinking_budget=2048)
    
    if response is None:
        raise ValueError("No response from Gemini model")
    
    return response.text



def clip_search_tool(
        database: A[NanoVectorDB, D("The database object that supports querying with embeddings.")],
        event_description: A[str, D("A textual description of the event to search for.")],
        top_k: A[int, D("The maximum number of top results to retrieve. Just use the default value.")] = 16
) -> str:
    """
    Searches for events in a video clip database based on a given event description and retrieves the top-k most relevant video clip captions.

    Returns:
        str: A formatted string containing the concatenated captions of the searched video clip scripts.

    Notes:
        - This function utilizes the Gemini Embedding API to generate embeddings for the input text.
        - Use default values for `top_k` to limit the number of results returned.
    """
    assert isinstance(database, NanoVectorDB), "Database must be an instance of NanoVectorDB"
    api_key = os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    res = client.models.embed_content(
        model=config.GEMINI_EMBEDDING_MODEL_NAME,
        contents=event_description
    )
    query_emb = res.embeddings[0].values
    results = database.query(
        query_emb,
        top_k=top_k,
    )
    captions = [
        (data['time_start_secs'], data['caption'])
        for i, data in enumerate(results)
    ]
    captions = sorted(captions, key=lambda x: x[0])
    captions = "\n".join([cap[1] for cap in captions])
    return f"Here is the searched video clip scripts:\n\n" + captions


def global_browse_tool(
        database: A[NanoVectorDB, D("The database object that supports querying with embeddings.")],
        query: A[str, D("A textual description which will be used to search for relevant video clips in the database.")],
) -> str:
    """
    Analyzes a video database to answer a detailed question by first searching for relevant video clips and then generating a comprehensive answer based on their captions.

    Args:
        database (NanoVectorDB): The database object that supports querying with embeddings.
        query (str): A textual description or question to search for in the video.

    Returns:
        str: A JSON string containing the subject registry and the model's answer to the query based on the most relevant video clips.
    """
    # search related clips
    assert isinstance(database, NanoVectorDB), "Database must be an instance of NanoVectorDB"
    api_key = os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    res = client.models.embed_content(
        model=config.GEMINI_EMBEDDING_MODEL_NAME,
        contents=query
    )
    query_emb = res.embeddings[0].values
    results = database.query(
        query_emb,
        top_k=config.GLOBAL_BROWSE_TOPK,
    )
    captions = [
        (data['time_start_secs'], data['caption'])
        for i, data in enumerate(results)
    ]
    captions = sorted(captions, key=lambda x: x[0])
    captions = "\n".join([cap[1] for cap in captions])

    clip_captions = f"Here is the searched video clip scripts:\n\n" + captions

    # ask the question using Gemini

    prompt = (
        "You are a knowledgeable assistant specializing in analyzing video content and providing detailed, insightful answers.\n\n"
        "Below are descriptions of video clips, each with its corresponding timestamp. "
        "Carefully review the sequence of events, the details and movements of objects, and the actions and poses of people. "
        "Based on these observations, provide a thorough and specific answer to the following question, referencing key events and timestamps as appropriate.\n\n"
        f"Question: {query}\n\n{clip_captions}"
    )

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set")
    
    client = genai.Client(api_key=api_key)
    response = generate_with_retry(client, config.GEMINI_VLM_MODEL_NAME, [prompt], temperature=0.1, thinking_budget=2048)
    
    if response is None:
        raise ValueError("No response from Gemini model")

    subject_registry = database.get_additional_data()['subject_registry']
    return json.dumps({'subject_registry': subject_registry, 'query_related_event': response.text})


def convert_seconds_to_hhmmss(seconds):
    hours = int(seconds // 3600)
    seconds %= 3600
    minutes = int(seconds // 60)
    seconds %= 60
    return f"{hours:02}:{minutes:02}:{seconds:02}"

def convert_hhmmss_to_seconds(hhmmss):
    hhmmss = hhmmss.split('.')[0]
    parts = hhmmss.split(":")
    if len(parts) < 2:
        raise ValueError("Invalid time format. Expected HH:MM:SS.")
    elif len(parts) == 2:
        parts = ["00"] + parts
    hours, minutes, seconds = map(int, parts)
    return hours * 3600 + minutes * 60 + seconds

def is_covered(d,N):
    i=sorted((int(a),int(b))for a,b in(map(lambda x:x.split('_'),d)));c=0
    return all(s==c and not (c:=e) for s,e in i) and c==N

def init_single_video_db(video_caption_json_path, output_video_db_path, emb_dim, video_path):
    vdb = NanoVectorDB(emb_dim, storage_file=output_video_db_path)
    # with open(video_caption_json_path, "r") as f:
    #     captions = json.load(f)
    # subject_registry = captions.pop('subject_registry', captions.pop('character_registry', None))            
    # video_length = max([float(k.split("_")[1]) for k in captions.keys()])
    # if not is_covered(captions.keys(), video_length):
    #     error_msg = (f"Fail to build video database for video {video_caption_json_path.split("/")[-3]}. Get None video clip captions for some clips in the video.")
    #     raise ValueError(error_msg)
    # video_length = convert_seconds_to_hhmmss(video_length)
    if os.path.exists(output_video_db_path):
        print(f"Database {output_video_db_path} already exists.")
    else:
        cap2emb_list = preprocess_captions(video_caption_json_path)
        data = []
        for idx, (timestamp, cap, emb) in enumerate(cap2emb_list):
            t1 = convert_seconds_to_hhmmss(timestamp[0])
            t2 = convert_seconds_to_hhmmss(timestamp[1])
            prefix = f"[From {t1} to {t2} seconds]\n"
            data.append(
                {
                    "__vector__": np.array(emb),
                    "time_start_secs": timestamp[0],
                    "time_end_secs": timestamp[1],
                    "caption": prefix + cap['caption'],
                }
            )
        _ = vdb.upsert(data)
        with open(video_caption_json_path, "r") as f:
            captions = json.load(f)
        subject_registry = captions.pop('subject_registry', captions.pop('character_registry', None))          
        video_length = max([float(k.split("_")[1]) for k in captions.keys()])
        video_length = convert_seconds_to_hhmmss(video_length)
        addtional_data = {
            'subject_registry': subject_registry,
            'video_length': video_length,
            'video_file_root': os.path.dirname(os.path.dirname(video_caption_json_path)),
            'fps': getattr(config, "VIDEO_FPS", 2),
            'video_path': str(video_path),
        }
        vdb.store_additional_data(**addtional_data)
        vdb.save()
    return vdb


def preprocess_captions(caption_json_path):
    with open(caption_json_path, "r") as f:
        captions = json.load(f)
    scripts = []
    captions.pop('subject_registry', None)
    captions.pop('character_registry', None)
    for idx, (timestamp, cap_info) in enumerate(captions.items()):
        if cap_info.get('caption') is None or len(cap_info['caption']) == 0:
            print(f"Empty caption information for {timestamp} in {caption_json_path}")
            continue
        elif isinstance(cap_info['caption'], list):
            cap_info['caption'] = cap_info['caption'][0]
        elif not isinstance(cap_info['caption'], str):
            print(f"Invalid caption type for {cap_info['caption']}")
            cap_info['caption'] = str(cap_info['caption'])
        timestamp = list(map(float, timestamp.split("_")))
        scripts.append((timestamp, cap_info['caption'], cap_info))

    # batchify
    batch_size = 100
    batched_scripts = []
    print(f"Embedding {len(scripts)} captions...")
    for i in range(0, len(scripts), batch_size):
        batch = scripts[i:i+batch_size]
        batched_scripts.append(batch)
    cap2emb_list = []
    with multiprocessing.Pool(os.cpu_count() // 2) as pool:
        with tqdm(total=len(scripts), desc="Embedding captions...") as pbar:
            for result in pool.imap_unordered(
                single_batch_embedding_task,
                batched_scripts,
            ):
                cap2emb_list.extend(result)
                pbar.update(len(result))
    return cap2emb_list


def single_batch_embedding_task(data):
    timestamps, captions, cap_infos = map(list, (zip(*data)))
    api_key = os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    
    max_tries = 3
    while max_tries > 0:
        try:
            res = client.models.embed_content(
                model=config.GEMINI_EMBEDDING_MODEL_NAME,
                contents=captions
            )
            embeddings = [emb.values for emb in res.embeddings]
            if len(embeddings) == len(captions):
                return list(zip(timestamps, cap_infos, embeddings))
        except Exception as e:
            max_tries -= 1
            if max_tries > 0:
                print(f"Error in embedding {timestamps}: {e}. Retrying...")
            else:
                raise ValueError(f"Failed to get embeddings for {timestamps} {captions}: {e}")
    raise ValueError(f"Failed to get embeddings for {timestamps} {captions}")
