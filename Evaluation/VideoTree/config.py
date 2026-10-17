GEMINI_VLM_MODEL_NAME = "gemini-3-flash-preview"
TEMPERATURE = 0.0
# Cap per-call thinking tokens. 0 disables thinking-token generation.
GEMINI_THINKING_BUDGET = 512

# Video sampling and EVA embedding
SAMPLE_FPS = 1.0
EMBED_BATCH_SIZE = 32

# VideoTree (paper-style defaults for EgoSchema-like long videos)
INIT_CLUSTER_NUM = 8
MAX_BREADTH = 32
MAX_DEPTH = 3
BRANCH_WIDTH = 4
RELEVANCE_HIGH_COUNT_THRESHOLD = 4

# Captioning / reasoning controls
CAPTION_CHUNK_SIZE = 10
FRAME_MAX_DIM = 768
JPEG_QUALITY = 85

RANDOM_SEED = 42
