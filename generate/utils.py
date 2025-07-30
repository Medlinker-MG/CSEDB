import re
from config import MODEL_COLORS


def parse_time_interval(time_str):
    """
    Parse time interval string like '10s', '5min', '1h' and return seconds.

    Args:
        time_str: Time string with unit (s, min, h)

    Returns:
        int: Time interval in seconds

    Raises:
        ValueError: If time format is invalid
    """
    if not time_str:
        return None

    # Use regex to parse time string
    match = re.match(
        r"^(\d+)\s*(s|sec|second|seconds|min|minute|minutes|h|hour|hours)$",
        time_str.lower().strip(),
    )
    if not match:
        raise ValueError(
            f"Invalid time format: {time_str}. Use format like '10s', '5min', '1h'"
        )

    value = int(match.group(1))
    unit = match.group(2)

    if unit in ["s", "sec", "second", "seconds"]:
        return value
    elif unit in ["min", "minute", "minutes"]:
        return value * 60
    elif unit in ["h", "hour", "hours"]:
        return value * 3600
    else:
        raise ValueError(f"Unknown time unit: {unit}")


def parse_models_with_concurrency(models_args):
    """
    Parse the models argument list to extract model names and their concurrency levels.

    Args:
        models_args: List of strings from the --models argument

    Returns:
        Dictionary mapping model names to their concurrency levels
    """
    models_concurrency = {}
    i = 0
    while i < len(models_args):
        model_name = models_args[i]

        # Check if the next item is a number (concurrency level)
        if i + 1 < len(models_args) and models_args[i + 1].isdigit():
            concurrency = int(models_args[i + 1])
            i += 2  # Skip both the model name and concurrency level
        else:
            concurrency = 1  # Default concurrency
            i += 1  # Skip just the model name

        models_concurrency[model_name] = concurrency

    return models_concurrency


def get_model_color(model_name):
    """
    Get the color for a model name for display purposes.

    Args:
        model_name: Name of the model

    Returns:
        str: Color name for the model
    """
    return MODEL_COLORS.get(model_name, "white")
