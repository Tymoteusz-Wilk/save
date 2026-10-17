PREPROCESSING_MODEL = "gemini-2.5-flash-lite"   # Stage A: question-agnostic captioning
ANALYSIS_MODEL      = "gemini-3-flash-preview"  # Stage B: intention analysis + answer generation
TEMPERATURE      = 0.0

# Segment settings (paper Sec. 3.2: "10s video segments")
SEGMENT_SECS     = 10      # seconds per 10s captioning segment
CAPTION_FPS      = 2.0     # 2 fps → 20 frames per 10s segment (paper footnote 2)

# Character selection: 2-minute super-segments at 0.25 fps (paper footnote 3: 30 frames, 2min segs)
CHAR_SEGMENT_SECS = 120    # 2-minute window for character extraction
CHAR_SELECT_FPS   = 0.25   # 0.25 fps × 120s = 30 frames per 2-min window

SCENE_MERGE_NEXT_FRAMES = 3

# Frame counts (paper Sec. 3.4 / controlled context length = 32)
FRAMES_LOCAL_ANALYSIS  = 32  # frames per segment for local goal-aware analysis
FRAMES_GLOBAL_ANALYSIS = 1   # 1 frame per segment for global reasoning

INTENTION_CHUNK_SIZE = 32

# Image settings
FRAME_MAX_DIM = 768
JPEG_QUALITY  = 85
