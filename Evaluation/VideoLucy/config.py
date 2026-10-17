GEMINI_COARSE_MODEL = "gemini-2.5-flash-lite"          # captioning agent — coarse memory only
GEMINI_VLM_MODEL_NAME = "gemini-3-flash-preview"  # fine/ultra-fine captioning + all reasoning agents
TEMPERATURE = 0.0
THINKING_BUDGET = 2048  # max thinking tokens per call (None to disable)
MAX_ITERATIONS = 5  # paper Fig. 6b: optimal at 5

# ---------------------------------------------------------------------------
# Temporal scopes (seconds) — LVBench, Appendix A.1
# Tiers by video duration: short <3600s, medium 3600-5400s, long >5400s
# ---------------------------------------------------------------------------
LVBENCH_DURATION_THRESHOLDS = [3600, 5400]
LVBENCH_TC = [100, 150, 200]   # coarse scope per tier
LVBENCH_TF = [10,  10,  10]   # fine scope per tier

# ---------------------------------------------------------------------------
# Temporal scopes for Minerva — using MLVU settings (wide duration coverage)
# Tiers: short <600s, medium 600-1200s, long 1200-3600s, extra-long >3600s
# ---------------------------------------------------------------------------
MINERVA_DURATION_THRESHOLDS = [600, 1200, 3600]
MINERVA_TC = [30,  60, 100, 200]
MINERVA_TF = [ 5,   5,  10,  10]

TUF = 1  # ultra-fine temporal scope in seconds (all benchmarks)

# ---------------------------------------------------------------------------
# Frame sampling rates (paper Appendix A.1)
# ---------------------------------------------------------------------------
FPS_COARSE = 1.0   # coarse memory: 1 FPS
FPS_FINE   = 2.0   # fine + ultra-fine: 2 FPS

# Init localization: top-2 periods + ±1 neighborhood expansion → 2-6 periods (repo's question_type_judge_prompt)
INIT_TOP_K = 2

# Image settings
FRAME_MAX_DIM = 768
JPEG_QUALITY  = 85
