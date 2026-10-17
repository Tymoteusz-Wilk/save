GEMINI_VLM_MODEL_NAME = "gemini-3-flash-preview"

# VCA-style hyperparameters
NUM_SAMPLED_FRAMES_PER_STEP = 4      # paper describes N sampled frames => N+1 subsegments
MEMORY_BUFFER_SIZE = 16              # LVBench paper setting
MAX_ITERATIONS = 5
TEMPERATURE = 0.5

# image preprocessing
JPEG_QUALITY = 85