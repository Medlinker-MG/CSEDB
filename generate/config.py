# Configuration module for the evaluation system

# Default models to run if not specified by the user
DEFAULT_MODELS = ["deepseek-r1", "MG"]

# Map model names to their field names in the JSON
# This maps the models you specify on the command line to their
# corresponding field names in the JSON structure
# model to json key
M2K = {
    "deepseek-r1": "ds_res",
    "MG": "mg_res",
    "claude": "claude_res",
    "qwen": "qwen_res",
    "gemini": "gemini_res",
    "o3": "o3_res",
    "mgplus": "mgplus_res",
}

# model to prompt key
M2PK = {
    "deepseek-r1": "ds",
    "MG": "mg",
    "claude": "claude",
    "qwen": "qwen",
    "gemini": "gemini",
    "o3": "o3",
    "mgplus": "mgplus",
}

# Default VS configurations - list of (model1, model2) tuples to compare
# model1 is always "MG" as reference
DEFAULT_VS = [("MG", "deepseek-r1"), ("MG", "claude"), ("MG", "qwen")]

VS_EVAL_PROMPT = "NOT PUBLIC" # You can send email to it@medlinker.com to apply for it.

# Model colors for display
MODEL_COLORS = {
    "MG": "green",
    "deepseek-r1": "cyan",
    "claude": "magenta",
    "qwen": "yellow",
    "ds2": "blue",
    "gemini": "bright_blue",
    "o3": "bright_green",
    "mgplus": "bright_magenta",
}

# Timeout settings for different models (in seconds)
MODEL_TIMEOUTS = {
    "MG": 1800,  # 30 minutes for MG
    "mgplus": 1800,  # 30 minutes for mgplus
    "claude": 1800,  # 30 minutes for claude
    "qwen": 1800,  # 30 minutes for qwen
    "deepseek-r1": 1800,  # 30 minutes for deepseek
    "ds2": 1800,  # 30 minutes for ds2
    "gemini": 1800,  # 30 minutes for gemini
    "o3": 1800,  # 30 minutes for o3
}

# Default LLM client settings
LLM_CLIENT_CONFIG = {"api_key": "EMPTY", "base_url": "http://127.0.0.1:5000/v1"}

# Default API call settings
API_CALL_CONFIG = {"temperature": 1, "stream": False}
