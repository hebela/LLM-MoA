PROPOSER_MODELS = [
    "nvidia/nemotron-3-super-120b-a12b:free",  # 120B MoE, confirmed working
    "openai/gpt-oss-20b:free",                 # 20B MoE, OpenAI open-weight
    "nvidia/nemotron-3-nano-30b-a3b:free",        # 30B MoE, replacing llama-3.2-3b (returned None)
    "nvidia/nemotron-nano-9b-v2:free",          # 9B, reasoning-capable
]

GEMINI_MODEL = "gemini-2.5-flash"

AGGREGATOR_MODEL = "claude-sonnet-4-6"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

PROPOSER_MAX_TOKENS = 2048
GEMINI_MAX_TOKENS = 4096
AGGREGATOR_MAX_TOKENS = 2048
REQUEST_TIMEOUT = 60  # seconds per proposer call
