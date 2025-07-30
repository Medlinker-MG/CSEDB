# MG's API Key And Base you can send email to it@medlinker.com to apply for it.

CONFIGS = {
    "deepseek-r1": {
        "api_key": "Your API Key",
        "api_base": "Your API Base",
        "model": "deepseek-r1-0528",
        "capabilities": ["text"],
    },
    "deepseek-r1-old": {
        "api_key": "Your API Key",
        "api_base": "Your API Base",
        "model": "deepseek-r1",
        "capabilities": ["text"],
    },
    "qwen": {
        "api_key": "Your API Key",
        "api_base": "Your API Base",
        "model": "qwen3-235b-a22b",
        "capabilities": ["text"],
    },
    "MG": {
        "api_key": "Your API Key",
        "api_base": "Your API Base",
        "model": "medgpt",
        "capabilities": ["text"],
    },
    "claude": {
        "api_key": "Your API Key",
        "api_base": "Your API Base",
        "model": "claude-3-7-sonnet-20250219",
        "capabilities": ["text"],
    },
    "gemini": {
        "api_key": "Your API Key",
        "api_base": "Your API Base",
        "model": "gemini-2.5-pro-preview-05-06",
        "capabilities": ["text"],
    },
    "o3": {
        "model": "o3",
        "api_key": "Your API Key",
        "azure_endpoint": "Your Azure Endpoint",
        "capabilities": ["text"],
    },
}


# get current configuration
def get_current_config(config_name="qwen-max"):
    return CONFIGS[config_name]

