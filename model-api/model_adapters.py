import json
import random
from openai import OpenAI, AzureOpenAI
from config import (
    get_current_config,
)  # Assuming CONFIGS is needed for more robust alias handling later if desired
from error_handler import APIError
import time
import requests
from typing import Dict, Any, Generator


import logger

# Get model adapter specific logger, set level to INFO
logger = logger.get_logger("model_adapter", level="info", log_file=True)


# Define a function to safely get values from nested dictionary
def get_nested_value(data, *keys, default=None):
    """Safely get values from nested dictionary, return default value if any key doesn't exist"""
    for key in keys:
        try:
            data = data[key]
        except (KeyError, TypeError):
            return default
    return data


class ModelAdapter:
    """Unified model adapter - using OpenAI library"""

    def __init__(self, config):
        self.api_key = config.get("api_key")
        self.api_base = config.get("api_base")
        self.model = config.get("model")

        # Model type detection
        self.is_qwen = self.model.startswith("qwen")
        self.is_deepseek = self.model.startswith("deepseek")
        self.is_qwen3 = "qwen3" in self.model.lower()
        # Support o3 series models: o3, o3-2025-04-16, etc.
        self.is_o3 = self.model.lower().startswith("o3")
        # Support gpt series models and o3 models using the same processing logic
        self.is_gpt = self.model.lower().startswith("gpt")
        # Models using Azure processing logic
        self.use_azure_logic = self.is_o3 or self.is_gpt

        # Initialize client based on model type
        if self.use_azure_logic:
            # o3/gpt series models use AzureOpenAI client
            self.api_version = config.get("api_version", "2024-12-01-preview")
            self.azure_endpoint = config.get("azure_endpoint") or self.api_base
            self.client = AzureOpenAI(
                api_version=self.api_version,
                azure_endpoint=self.azure_endpoint,
                api_key=self.api_key,
            )
            logger.info(
                f"Initialize {self.model} model AzureOpenAI client: model={self.model}, endpoint={self.azure_endpoint}, api_version={self.api_version}"
            )
        else:
            # Other models use standard OpenAI client
            self.client = OpenAI(api_key=self.api_key, base_url=self.api_base)

        # Model capabilities
        self.capabilities = config.get("capabilities", ["text"])
        self.is_multimodal = (
            "image" in self.capabilities or "video" in self.capabilities
        )

        logger.info(
            f"Initialize model adapter: {self.model}, multimodal support: {self.is_multimodal}"
        )
        logger.info(
            f"Model type: qwen={self.is_qwen}, deepseek={self.is_deepseek}, qwen3={self.is_qwen3}, o3={self.is_o3}, gpt={self.is_gpt}"
        )

    def _process_messages(self, messages):
        """Process message format, ensure text models use correct format"""
        if not messages:
            return messages

        processed_messages = []
        for msg in messages:
            # Copy message to avoid modifying original data
            new_msg = msg.copy()

            # Check content format
            if "content" in new_msg:
                content = new_msg["content"]

                # If it's a multimodal model, ensure correct content format
                if self.is_multimodal:
                    # If content is string, convert to multimodal format
                    if isinstance(content, str):
                        new_msg["content"] = [{"type": "text", "text": content}]
                # If it's a text-only model, ensure content format is string
                else:
                    # If content is multimodal format, convert to plain text
                    if isinstance(content, list):
                        # Extract all text parts and merge
                        text_parts = []
                        for part in content:
                            if (
                                isinstance(part, dict)
                                and part.get("type") == "text"
                                and "text" in part
                            ):
                                text_parts.append(part["text"])
                        new_msg["content"] = " ".join(text_parts)

            processed_messages.append(new_msg)

        return processed_messages

    def process_chat_completion(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process chat completion request"""
        try:
            # Process message format
            messages = data.get("messages", [])
            processed_messages = self._process_messages(messages)

            # Check if only return search results
            only_search = data.get("only_search", False)

            # Prepare parameters
            kwargs = {
                "model": self.model,
                "messages": processed_messages,
                "stream": False,
            }

            # Special handling for o3/gpt models: parameter restrictions
            if self.use_azure_logic:
                # o3/gpt models use max_completion_tokens parameter
                max_tokens_value = data.get(
                    "max_tokens", data.get("max_completion_tokens", 32000)
                )
                kwargs["max_completion_tokens"] = max_tokens_value
                logger.info(
                    f"{self.model} model uses max_completion_tokens: {max_tokens_value}"
                )

                # Only o3 models have temperature restrictions, gpt models use normal parameters
                if self.is_o3:
                    if "temperature" in data:
                        if data["temperature"] != 1.0:
                            logger.warning(
                                f"o3 series models do not support custom temperature value {data['temperature']}, using default value 1.0"
                            )
                        kwargs["temperature"] = 1.0

                    # o3 models do not support top_p parameter, ignore user setting
                    if "top_p" in data:
                        logger.warning(
                            f"o3 series models do not support top_p parameter, ignored: {data['top_p']}"
                        )
                    # Do not pass top_p parameter to o3 models
                elif self.is_gpt:
                    # gpt models use normal parameters
                    if "temperature" in data:
                        kwargs["temperature"] = data["temperature"]
                    if "top_p" in data:
                        kwargs["top_p"] = data["top_p"]
            else:
                # Other models use normal parameters
                kwargs["temperature"] = data.get("temperature", 0.7)
                kwargs["top_p"] = data.get("top_p", 1.0)
                kwargs["max_tokens"] = data.get("max_tokens", 8192)

            # Support top_k parameter, put into extra_body (but o3/gpt series models don't support it)
            if (
                "top_k" in data
                and data["top_k"] is not None
                and not self.use_azure_logic
            ):
                if "extra_body" not in kwargs:
                    kwargs["extra_body"] = {}
                kwargs["extra_body"]["top_k"] = data["top_k"]
            elif "top_k" in data and data["top_k"] is not None and self.use_azure_logic:
                logger.warning(
                    f"The {self.model} model does not support the top_k parameter, ignored: {data['top_k']}"
                )

            if (
                "enable_search" in data
                and data["enable_search"] is not None
                and not self.use_azure_logic
            ):
                if "extra_body" not in kwargs:
                    kwargs["extra_body"] = {}
                kwargs["extra_body"]["enable_search"] = data["enable_search"]
            elif (
                "enable_search" in data
                and data["enable_search"] is not None
                and self.use_azure_logic
            ):
                logger.warning(
                    f"The {self.model} model does not support the enable_search parameter, ignored: {data['enable_search']}"
                )

            if (
                only_search
                and data.get("enable_search", False)
                and not self.use_azure_logic
            ):
                if "extra_body" not in kwargs:
                    kwargs["extra_body"] = {}
                kwargs["extra_body"]["only_search"] = True
                logger.info("Only return search results mode enabled")
            elif (
                only_search
                and data.get("enable_search", False)
                and self.use_azure_logic
            ):
                logger.warning(
                    f"The {self.model} model does not support search functionality, ignored only_search parameter"
                )

            if "tools" in data and data["tools"]:
                kwargs["tools"] = data["tools"]
                if "tool_choice" in data:
                    kwargs["tool_choice"] = data["tool_choice"]
                elif not data.get("tool_choice"):
                    kwargs["tool_choice"] = "auto"
                logger.info(
                    f"Added streaming tool call support: {len(data['tools'])} tools"
                )

            extra_body = data.get("extra_body", {})

            if self.is_qwen3:
                kwargs["extra_body"] = kwargs.get("extra_body", {})

                if not data.get("stream", False):
                    kwargs["extra_body"]["enable_thinking"] = False
                    logger.info(
                        "Qwen3 model non-streaming request: set enable_thinking=false"
                    )
                else:
                    if "enable_thinking" in extra_body:
                        kwargs["extra_body"]["enable_thinking"] = extra_body.get(
                            "enable_thinking", False
                        )
                        logger.info(
                            f"Qwen3 model set thinking mode (via extra_body): {kwargs['extra_body']['enable_thinking']}"
                        )
                    elif "enable_thinking" in data:
                        kwargs["extra_body"]["enable_thinking"] = data.get(
                            "enable_thinking", False
                        )
                        logger.info(
                            f"Qwen3 model set thinking mode (direct parameter): {kwargs['extra_body']['enable_thinking']}"
                        )
                    else:
                        kwargs["extra_body"]["enable_thinking"] = False
                        logger.debug(
                            "Qwen3 no explicit thinking mode parameter set, using default false"
                        )

            if self.is_deepseek and self.model == "deepseek-r1":
                kwargs["tool_choice"] = "auto"

            response = self.client.chat.completions.create(**kwargs)
            response_dict = response.model_dump()

            if only_search and data.get("enable_search", False):
                if "choices" in response_dict and response_dict["choices"]:
                    choice = response_dict["choices"][0]
                    if "message" in choice and "search_results" in choice["message"]:
                        choice["message"]["content"] = ""
                        logger.info(
                            "Replaced response content with empty string, only kept search results"
                        )

            # Format response, ensure consistency with official API
            if "choices" in response_dict and response_dict["choices"]:
                for choice in response_dict["choices"]:
                    if "message" in choice:
                        # Ensure message contains all standard fields
                        message = choice["message"]
                        # Add possibly missing fields, set to null
                        if "refusal" not in message:
                            message["refusal"] = None
                        if "annotations" not in message:
                            message["annotations"] = None
                        if "audio" not in message:
                            message["audio"] = None
                        if "function_call" not in message:
                            message["function_call"] = None
                        if "tool_calls" not in message:
                            message["tool_calls"] = None

            # Add other standard fields
            if "service_tier" not in response_dict:
                response_dict["service_tier"] = None
            if "system_fingerprint" not in response_dict:
                response_dict["system_fingerprint"] = None

            # Format usage field
            if "usage" in response_dict:
                usage = response_dict["usage"]
                if "completion_tokens_details" not in usage:
                    usage["completion_tokens_details"] = None
                if "prompt_tokens_details" not in usage:
                    usage["prompt_tokens_details"] = None

            return response_dict

        except Exception as e:
            # Handle exceptions
            if hasattr(e, "status_code"):
                status_code = e.status_code
            else:
                status_code = 500

            error_message = str(e)
            error_type = "api_upstream_error"

            # Extract error details
            error_detail = {
                "exception_type": e.__class__.__name__,
            }

            # Try to get more detailed error information
            upstream_error = None
            if hasattr(e, "response") and e.response:
                try:
                    upstream_error = e.response.json()
                except (json.JSONDecodeError, AttributeError):
                    upstream_error = (
                        e.response.text if hasattr(e.response, "text") else str(e)
                    )

            raise APIError(
                message=error_message,
                status_code=status_code,
                error_type=error_type,
                upstream_error=upstream_error,
                error_detail=error_detail,
            )

    def process_chat_completion_stream(
        self, data: Dict[str, Any]
    ) -> Generator[str, None, None]:
        """Process streaming chat completion request"""
        try:
            messages = data.get("messages", [])
            processed_messages = self._process_messages(messages)

            only_search = data.get("only_search", False)

            kwargs = {
                "model": self.model,
                "messages": processed_messages,
                "stream": True,
            }

            if self.use_azure_logic:
                max_tokens_value = data.get(
                    "max_tokens", data.get("max_completion_tokens", 32000)
                )
                kwargs["max_completion_tokens"] = max_tokens_value
                logger.info(
                    f"{self.model} 模型使用 max_completion_tokens: {max_tokens_value}"
                )

                if self.is_o3:
                    if "temperature" in data:
                        if data["temperature"] != 1.0:
                            logger.warning(
                                f"o3 series models do not support custom temperature value {data['temperature']}, using default value 1.0"
                            )
                        kwargs["temperature"] = 1.0

                    if "top_p" in data:
                        logger.warning(
                            f"o3 series models do not support top_p parameter, ignored: {data['top_p']}"
                        )
                elif self.is_gpt:
                    if "temperature" in data:
                        kwargs["temperature"] = data["temperature"]
                    if "top_p" in data:
                        kwargs["top_p"] = data["top_p"]
            else:
                # Other models use normal parameters
                kwargs["temperature"] = data.get("temperature", 0.7)
                kwargs["top_p"] = data.get("top_p", 1.0)
                kwargs["max_tokens"] = data.get("max_tokens", 8192)

            # Support top_k parameter, put into extra_body (but o3/gpt series models don't support it)
            if (
                "top_k" in data
                and data["top_k"] is not None
                and not self.use_azure_logic
            ):
                if "extra_body" not in kwargs:
                    kwargs["extra_body"] = {}
                kwargs["extra_body"]["top_k"] = data["top_k"]
            elif "top_k" in data and data["top_k"] is not None and self.use_azure_logic:
                logger.warning(
                    f"The {self.model} model does not support the top_k parameter, ignored: {data['top_k']}"
                )

            if (
                "enable_search" in data
                and data["enable_search"] is not None
                and not self.use_azure_logic
            ):
                if "extra_body" not in kwargs:
                    kwargs["extra_body"] = {}
                kwargs["extra_body"]["enable_search"] = data["enable_search"]
            elif (
                "enable_search" in data
                and data["enable_search"] is not None
                and self.use_azure_logic
            ):
                logger.warning(
                    f"The {self.model} model does not support the enable_search parameter, ignored: {data['enable_search']}"
                )

            if (
                only_search
                and data.get("enable_search", False)
                and not self.use_azure_logic
            ):
                if "extra_body" not in kwargs:
                    kwargs["extra_body"] = {}
                kwargs["extra_body"]["only_search"] = True
                logger.info("Only return search results mode enabled")
            elif (
                only_search
                and data.get("enable_search", False)
                and self.use_azure_logic
            ):
                logger.warning(
                    f"The {self.model} model does not support search functionality, ignored only_search parameter"
                )

            if "tools" in data and data["tools"]:
                kwargs["tools"] = data["tools"]
                if "tool_choice" in data:
                    kwargs["tool_choice"] = data["tool_choice"]
                elif not data.get("tool_choice"):
                    kwargs["tool_choice"] = "auto"
                logger.info(
                    f"Added streaming tool call support: {len(data['tools'])} tools"
                )

            extra_body = data.get("extra_body", {})
            logger.debug(
                f"Request data: model={self.model}, is Qwen3={self.is_qwen3}, extra_body={extra_body}"
            )

            if self.is_qwen:
                if "modalities" in data:
                    kwargs["modalities"] = data.get("modalities", [])
                if "audio" in data:
                    kwargs["audio"] = data.get("audio", {})

                if self.is_qwen3:
                    kwargs["extra_body"] = kwargs.get("extra_body", {})

                    if "enable_thinking" in extra_body:
                        kwargs["extra_body"]["enable_thinking"] = extra_body.get(
                            "enable_thinking", False
                        )
                        logger.info(
                            f"Qwen3 streaming response set thinking mode (via extra_body): {kwargs['extra_body']['enable_thinking']}"
                        )
                    elif "enable_thinking" in data:
                        kwargs["extra_body"]["enable_thinking"] = data.get(
                            "enable_thinking", False
                        )
                        logger.info(
                            f"Qwen3 streaming response set thinking mode (direct parameter): {kwargs['extra_body']['enable_thinking']}"
                        )
                    else:
                        kwargs["extra_body"]["enable_thinking"] = False
                        logger.debug(
                            "Qwen3 streaming request: no explicit thinking mode parameter set, using default false"
                        )

            if self.is_deepseek and self.model == "deepseek-r1":
                kwargs["tool_choice"] = "auto"

            logger.debug(f"request data: {kwargs}")

            response = self.client.chat.completions.create(**kwargs)

            # Process streaming response
            is_thinking = False  # DeepSeek thinking mode variable
            # In search-only mode, whether search_results have been found
            search_results_found = False

            for chunk in response:
                logger.debug(f"get response chunk: {chunk}")
                try:
                    # Convert to dictionary
                    chunk_dict = chunk.model_dump()

                    # Add official API standard fields
                    if "service_tier" not in chunk_dict:
                        chunk_dict["service_tier"] = None
                    if "system_fingerprint" not in chunk_dict:
                        chunk_dict["system_fingerprint"] = None

                    # If only_search is enabled and partial response contains search_results
                    if only_search and data.get("enable_search", False):
                        # Check if contains search_results
                        if "choices" in chunk_dict and chunk_dict["choices"]:
                            choice = chunk_dict["choices"][0]
                            if (
                                "delta" in choice
                                and "search_results" in choice["delta"]
                            ):
                                # Found search_results, mark as found
                                search_results_found = True
                            # If search_results found and contains content, replace with empty string
                            if (
                                search_results_found
                                and "delta" in choice
                                and "content" in choice["delta"]
                            ):
                                choice["delta"]["content"] = ""

                    # Ensure delta field contains all standard fields
                    if "choices" in chunk_dict and chunk_dict["choices"]:
                        for choice in chunk_dict["choices"]:
                            if "delta" in choice:
                                delta = choice["delta"]
                                # If this is the first chunk and delta has role field, ensure other standard fields are added
                                if "role" in delta and delta["role"] == "assistant":
                                    if "refusal" not in delta:
                                        delta["refusal"] = None
                                    if "annotations" not in delta:
                                        delta["annotations"] = None
                                    if "audio" not in delta:
                                        delta["audio"] = None
                                    if "function_call" not in delta:
                                        delta["function_call"] = None
                                    if "tool_calls" not in delta:
                                        delta["tool_calls"] = None

                    # Tool call processing
                    if "choices" in chunk_dict and chunk_dict["choices"]:
                        choice = chunk_dict["choices"][0]

                        # Detect tool calls
                        if "delta" in choice and "tool_calls" in choice["delta"]:
                            logger.debug(
                                f"detected tool call stream: {json.dumps(choice['delta'], ensure_ascii=False)[:200]}"
                            )

                    # DeepSeek thinking mode processing
                    if self.is_deepseek:
                        if "choices" in chunk_dict and chunk_dict["choices"]:
                            choice = chunk_dict["choices"][0]

                            # Detect thinking mode start
                            if "delta" in choice and "tool_calls" in choice["delta"]:
                                tool_calls = choice["delta"]["tool_calls"]
                                if tool_calls:
                                    # Start thinking mode
                                    is_thinking = True
                                    logger.info(
                                        f"DeepSeek thinking mode started: {json.dumps(tool_calls, ensure_ascii=False)[:200]}..."
                                    )

                                    # construct thinking mode message
                                    thinking_chunk = {
                                        "id": chunk_dict.get("id", ""),
                                        "object": chunk_dict.get("object", ""),
                                        "created": chunk_dict.get("created", 0),
                                        "model": chunk_dict.get("model", self.model),
                                        "service_tier": None,
                                        "system_fingerprint": None,
                                        "choices": [
                                            {
                                                "index": choice.get("index", 0),
                                                "delta": {
                                                    "role": "thinking",
                                                    "content": tool_calls[0]
                                                    .get("function", {})
                                                    .get("arguments", ""),
                                                    "refusal": None,
                                                    "annotations": None,
                                                    "audio": None,
                                                    "function_call": None,
                                                    "tool_calls": None,
                                                },
                                                "finish_reason": None,
                                            }
                                        ],
                                    }

                                    logger.debug(
                                        f"Sending thinking chunk: {json.dumps(thinking_chunk, ensure_ascii=False)[:200]}..."
                                    )
                                    yield json.dumps(thinking_chunk, ensure_ascii=False)
                                    continue

                            # normal response content
                            if (
                                "delta" in choice
                                and "content" in choice["delta"]
                                and is_thinking
                            ):
                                # switch from thinking mode to response mode
                                is_thinking = False
                                logger.debug(
                                    "Switching from thinking mode to response mode"
                                )

                                # send role change instruction
                                role_chunk = {
                                    "id": chunk_dict.get("id", ""),
                                    "object": chunk_dict.get("object", ""),
                                    "created": chunk_dict.get("created", 0),
                                    "model": chunk_dict.get("model", self.model),
                                    "service_tier": None,
                                    "system_fingerprint": None,
                                    "choices": [
                                        {
                                            "index": choice.get("index", 0),
                                            "delta": {
                                                "role": "assistant",
                                                "refusal": None,
                                                "annotations": None,
                                                "audio": None,
                                                "function_call": None,
                                                "tool_calls": None,
                                            },
                                            "finish_reason": None,
                                        }
                                    ],
                                }

                                logger.debug(
                                    f"Sending role transition: {json.dumps(role_chunk, ensure_ascii=False)}"
                                )
                                yield json.dumps(role_chunk, ensure_ascii=False)

                    # ensure usage field format is correct
                    if "usage" in chunk_dict and isinstance(chunk_dict["usage"], dict):
                        usage = chunk_dict["usage"]
                        if (
                            "prompt_tokens" in usage
                            and "completion_tokens" in usage
                            and "total_tokens" not in usage
                        ):
                            # calculate total_tokens
                            usage["total_tokens"] = (
                                usage["prompt_tokens"] + usage["completion_tokens"]
                            )
                        # add extra usage fields
                        if "completion_tokens_details" not in usage:
                            usage["completion_tokens_details"] = None
                        if "prompt_tokens_details" not in usage:
                            usage["prompt_tokens_details"] = None

                    # serialize and send
                    yield json.dumps(chunk_dict, ensure_ascii=False)

                except Exception as e:
                    logger.error(f"process stream chunk error: {e}")
                    # use fallback structure to keep stream continuous
                    fallback_chunk = {
                        "id": f"fallback_{hash(str(chunk)) % 10000}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": self.model,
                        "service_tier": None,
                        "system_fingerprint": None,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": ""},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield json.dumps(fallback_chunk, ensure_ascii=False)

            logger.debug(f"request data: {kwargs}")
        except Exception as e:
            # handle connection exceptions and other issues
            logger.error(f"stream request exception: {e}")
            error_message = f"stream API request failed: {str(e)}"
            status_code = getattr(e, "status_code", 500)

            error_detail = {"exception_type": e.__class__.__name__}

            # try to get detailed error information
            upstream_error = None
            if hasattr(e, "response") and e.response:
                try:
                    upstream_error = e.response.json()
                except (json.JSONDecodeError, AttributeError):
                    upstream_error = (
                        e.response.text if hasattr(e.response, "text") else str(e)
                    )

            raise APIError(
                message=error_message,
                status_code=status_code,
                error_type="api_upstream_error",
                upstream_error=upstream_error,
                error_detail=error_detail,
            )

    def process_completion(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """process text completion request - convert it to chat completion request"""
        # convert completion request to chat completion format
        prompt = data.get("prompt", "")
        stream = data.get("stream", False)
        messages = [{"role": "user", "content": prompt}]

        # if it's a stream request, return the stream-related structure, but don't call the stream method
        if stream:
            logger.info(
                "MGAdapter: stream text completion request will be handled by main.py"
            )
            return {
                "id": f"cmpl-{int(time.time())}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": self.model,
                "choices": [
                    {"text": "", "index": 0, "logprobs": None, "finish_reason": None}
                ],
                "usage": {
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                },
                "service_tier": None,
                "system_fingerprint": None,
            }

        # o3 series model parameter restrictions
        if self.is_o3:
            if "temperature" in data and data["temperature"] != 1.0:
                logger.warning(
                    f"MG's o3 series model completion request does not support custom temperature value {data['temperature']}, using default value 1.0"
                )
                data["temperature"] = 1.0

            if "top_p" in data:
                logger.warning(
                    f"MG's o3 series models do not support top_p parameter, ignored: {data['top_p']}"
                )
                # remove top_p parameter
                data.pop("top_p", None)

        chat_data = {
            "messages": messages,
            "temperature": data.get("temperature", 0.7),
            "max_tokens": data.get("max_tokens", 8192),
            "stream": False,
            "enable_thinking": data.get("enable_thinking", False),
            "is_add_rag_doc": data.get("is_add_rag_doc", True),
        }

        # add top_p parameter only if it's not o3 model
        if not self.is_o3 and "top_p" in data:
            chat_data["top_p"] = data["top_p"]

        # pass sessionid if it exists (first get from data, then get from extra_body)
        if "sessionid" in data:
            chat_data["sessionid"] = data["sessionid"]
        elif (
            "extra_body" in data
            and isinstance(data["extra_body"], dict)
            and "sessionid" in data["extra_body"]
        ):
            chat_data["sessionid"] = data["extra_body"]["sessionid"]

        # get chat completion response
        chat_response = self.process_chat_completion(chat_data)

        # convert to completion format
        completion_response = {
            "id": chat_response.get("id", ""),
            "object": "text_completion",
            "created": chat_response.get("created", 0),
            "model": self.model,
            "choices": [
                {
                    "text": chat_response.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", ""),
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": chat_response.get("choices", [{}])[0].get(
                        "finish_reason", "stop"
                    ),
                }
            ],
            "usage": chat_response.get("usage", {}),
            "service_tier": None,
            "system_fingerprint": None,
        }

        return completion_response

    def process_completion_stream(
        self, data: Dict[str, Any]
    ) -> Generator[str, None, None]:
        """process stream text completion request - convert it to stream chat completion request"""
        # convert completion request to chat completion stream format
        prompt = data.get("prompt", "")
        messages = [{"role": "user", "content": prompt}]

        # o3 series model parameter restrictions
        if self.is_o3:
            if "temperature" in data and data["temperature"] != 1.0:
                logger.warning(
                    f"MG's o3 series model streaming completion request does not support custom temperature value {data['temperature']}, using default value 1.0"
                )
                data["temperature"] = 1.0

            if "top_p" in data:
                logger.warning(
                    f"MG's o3 series models do not support top_p parameter, ignored: {data['top_p']}"
                )
                # remove top_p parameter
                data.pop("top_p", None)

        chat_data = {
            "messages": messages,
            "temperature": data.get("temperature", 0.7),
            "max_tokens": data.get("max_tokens", 8192),
            "stream": True,
            "enable_thinking": data.get("enable_thinking", False),
            "is_add_rag_doc": data.get("is_add_rag_doc", True),
        }

        # add top_p parameter only if it's not o3 model
        if not self.is_o3 and "top_p" in data:
            chat_data["top_p"] = data["top_p"]

        # pass sessionid if it exists (first get from data, then get from extra_body)
        if "sessionid" in data:
            chat_data["sessionid"] = data["sessionid"]
        elif (
            "extra_body" in data
            and isinstance(data["extra_body"], dict)
            and "sessionid" in data["extra_body"]
        ):
            chat_data["sessionid"] = data["extra_body"]["sessionid"]

        # reuse the result of stream chat completion method
        for chunk_str in self.process_chat_completion_stream(chat_data):
            try:
                chat_chunk = json.loads(chunk_str)

                # convert to completion stream format
                completion_chunk = {
                    "id": chat_chunk.get("id", ""),
                    "object": "text_completion.chunk",
                    "created": chat_chunk.get("created", 0),
                    "model": chat_chunk.get("model", self.model),
                    "choices": [
                        {
                            "text": chat_chunk.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", ""),
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": chat_chunk.get("choices", [{}])[0].get(
                                "finish_reason", None
                            ),
                        }
                    ],
                    "service_tier": None,
                    "system_fingerprint": None,
                }

                yield json.dumps(completion_chunk, ensure_ascii=False)

            except Exception as e:
                logger.error(
                    f"serialize completion data error: {e}, use simplified structure"
                )
                # simplified fallback structure
                simple_chunk = {
                    "id": "simple_" + str(int(time.time())),
                    "object": "text_completion.chunk",
                    "model": self.model,
                    "choices": [{"text": "", "index": 0}],
                    "service_tier": None,
                    "system_fingerprint": None,
                }
                yield json.dumps(simple_chunk, ensure_ascii=False)


class MGAdapter:
    """Model adapter for adapting MedGPT through API"""

    def __init__(self, config):
        self.api_key = config.get("api_key", "")  # Default token
        self.api_base = config.get("api_base", "")
        self.model = config.get("model", "medgpt")
        self.session_type = config.get("session_type", 89)
        self.version = config.get("version", "1221#MG3")
        self.content_type = config.get("content_type", "stream")
        self.doctor_id = config.get("doctor_id", 0)

        # Model capabilities
        self.capabilities = config.get("capabilities", ["text"])
        self.is_multimodal = False  # MedGPT does not support multimodal

        # Detect if it's o3 series model
        self.is_o3 = "o3" in self.model.lower()

        logger.info(
            f"Initialize MedGPT adapter: {self.model}, API base URL: {self.api_base}, o3 mode: {self.is_o3}"
        )

    def _prepare_payload(self, sessionid, content, messages=None):
        """Prepare payload for MedGPT API request"""
        if messages is None:
            # If no messages provided, construct directly using content
            # Ensure content is in string format
            if isinstance(content, list):
                # if content is multimodal format, extract text content
                extracted_text = ""
                for item in content:
                    if (
                        isinstance(item, dict)
                        and item.get("type") == "text"
                        and "text" in item
                    ):
                        extracted_text += item["text"]
                content = extracted_text
            messages = [{"role": "user", "content": content}]
        else:
            # process multimodal content in messages
            processed_messages = []
            for msg in messages:
                new_msg = msg.copy()
                if "content" in new_msg and isinstance(new_msg["content"], list):
                    # if content is multimodal format, extract text content
                    extracted_text = ""
                    for item in new_msg["content"]:
                        if (
                            isinstance(item, dict)
                            and item.get("type") == "text"
                            and "text" in item
                        ):
                            extracted_text += item["text"]
                    new_msg["content"] = extracted_text
                processed_messages.append(new_msg)
            messages = processed_messages

        return {
            "sessionid": sessionid,
            "sessionType": self.session_type,
            "version": self.version,
            "messages": messages,
            "assistant_messages": [],
            "contentType": self.content_type,
            "doctor_id": self.doctor_id,
        }

    def _format_reference_data(self, rag_data):
        """Format reference document information"""
        if not rag_data or not isinstance(rag_data, dict):
            return ""

        reference_data = rag_data.get("reference_data", [])
        if not reference_data:
            return ""

        references = []
        for ref in reference_data:
            if isinstance(ref, dict):
                order_number = ref.get("序号", "")
                name = ref.get("名称", "")
                if order_number and name:
                    references.append(f"[{order_number}]{name}")

        if references:
            return "\n\n引用文献：\n" + "\n".join(references)

        return ""

    def _get_headers(self):
        """Get headers for MedGPT API request"""
        return {
            "DNT": "1",
            "token": self.api_key,
            "User-Agent": "Apifox/1.0.0 (https://apifox.com)",
            "Content-Type": "application/json",
        }

    def _iterate_medgpt_stream_events(
        self, sessionid, content, messages=None, is_debug_info=False
    ):
        """Initiate MedGPT API request and generate streaming response events"""
        logger.info(
            f"Start MedGPT API request: sessionid={sessionid}, content={content}"
        )

        try:
            # prepare request data
            payload = self._prepare_payload(sessionid, content, messages)
            headers = self._get_headers()

            # send POST request, enable streaming response
            response = requests.post(
                self.api_base, headers=headers, json=payload, stream=True
            )
            response.raise_for_status()  # check response status

            # response data accumulator
            resp_obj = {
                "thinking1": "",
                "thinking2": "",
                "thinking_time": 0,
                "content": "",
                "rag_data": None,
            }

            # process streaming response
            for line in response.iter_lines():
                try:
                    data = line.decode("utf-8")  # explicitly specify encoding

                    if is_debug_info:
                        logger.debug(f"MedGPT streaming response line: {data}")

                    # process data format
                    if data.endswith("|||"):
                        data = data.rstrip("|||")

                    if not data:  # ignore empty lines
                        continue

                    # parse JSON data
                    json_data = json.loads(data)
                    content = json_data["data"]["answer"][0]["content"]
                    content_obj = json.loads(content)

                    # process different types of content
                    if "rag_step" in content_obj:
                        step = get_nested_value(content_obj, "rag_step", "step")
                        if step == "organize_content":
                            resp_obj["rag_data"] = get_nested_value(
                                content_obj, "rag_step", "data"
                            )
                            yield {"type": "rag_data", "data": resp_obj["rag_data"]}

                    elif "thinking1" in content_obj:
                        tmp_data = get_nested_value(
                            content_obj, "thinking1", default=""
                        )
                        resp_obj["thinking1"] = resp_obj["thinking1"] + tmp_data
                        yield {"type": "thinking1", "data": tmp_data}

                    elif "thinking2" in content_obj:
                        tmp_data = get_nested_value(
                            content_obj, "thinking2", default=""
                        )
                        resp_obj["thinking2"] = resp_obj["thinking2"] + tmp_data
                        yield {"type": "thinking2", "data": tmp_data}

                    elif "content" in content_obj:
                        tmp_data = get_nested_value(content_obj, "content", default="")
                        resp_obj["content"] = resp_obj["content"] + tmp_data
                        yield {"type": "content", "data": tmp_data}

                    elif "thinking_time" in content_obj:
                        tmp_data = get_nested_value(
                            content_obj, "thinking_time", default=0
                        )
                        resp_obj["thinking_time"] = tmp_data
                        yield {"type": "thinking_time", "data": tmp_data}

                except json.JSONDecodeError as e:
                    logger.error(
                        f"parse MedGPT streaming response JSON error: {e}, data: {data}"
                    )
                except Exception as e:
                    logger.error(
                        f"process MedGPT streaming response line error: {e}, data: {data}"
                    )

            # request processing completed
            logger.info(
                f"MedGPT API request completed, got response: {resp_obj['content'][:100]}..."
            )
            yield {
                "type": "complete",
                "data": resp_obj,
            }  # finally send complete aggregated data

        except requests.exceptions.RequestException as e:
            logger.error(f"MedGPT API request exception: {e}")
            error_message = f"MedGPT API request failed: {str(e)}"
            raise APIError(
                message=error_message,
                status_code=getattr(e, "status_code", 500),
                error_type="api_upstream_error",
                upstream_error=str(e),
                error_detail={"exception_type": e.__class__.__name__},
            )

    def process_chat_completion(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process chat completion request, compatible with OpenAI format"""
        try:
            # Extract messages and parameters from request
            messages = data.get("messages", [])
            stream = data.get("stream", False)

            # If request is streaming, return structure needed for streaming processing, don't call streaming method
            if stream:
                # We only return dictionary compliant with OpenAI API format, don't call streaming processing method
                # Streaming processing will be handled by streaming processing logic in main.py calling process_chat_completion_stream method
                logger.info("MGAdapter: 流式请求将由main.py处理")
                return {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": self.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "function_call": None,
                                "tool_calls": None,
                                "refusal": None,
                                "annotations": None,
                                "audio": None,
                            },
                            "finish_reason": None,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "total_tokens": None,
                        "completion_tokens_details": None,
                        "prompt_tokens_details": None,
                    },
                    "service_tier": None,
                    "system_fingerprint": None,
                }

            # extract user message
            user_message = None
            for msg in reversed(messages):  # from latest message to previous
                if msg.get("role") == "user":
                    user_content = msg.get("content")
                    # check if it's multimodal content
                    if isinstance(user_content, list):
                        # extract text content
                        extracted_text = ""
                        for item in user_content:
                            if (
                                isinstance(item, dict)
                                and item.get("type") == "text"
                                and "text" in item
                            ):
                                extracted_text += item["text"]
                        user_message = extracted_text
                    else:
                        user_message = user_content
                    break

            if not user_message:
                raise APIError(
                    message="未找到用户消息",
                    status_code=400,
                    error_type="invalid_request_error",
                    error_detail={"reason": "没有找到用户消息"},
                )

            # generate session ID (first get from data, then get from extra_body, then generate default value)
            sessionid = data.get("sessionid")
            if (
                not sessionid
                and "extra_body" in data
                and isinstance(data["extra_body"], dict)
            ):
                sessionid = data["extra_body"].get("sessionid")
            if not sessionid:
                sessionid = (
                    f"wyx_api_{int(time.time())}_{random.randint(100000, 999999)}"
                )

            # get whether to add reference document parameter, default is True
            is_add_rag_doc = data.get("is_add_rag_doc", True)

            # o3 series model parameter restrictions
            if self.is_o3:
                if "temperature" in data and data["temperature"] != 1.0:
                    logger.warning(
                        f"MG's o3 series model does not support custom temperature value {data['temperature']}, using default value 1.0"
                    )
                    # force set temperature to 1.0
                    data = (
                        data.copy()
                    )  # create data copy to avoid modifying original data
                    data["temperature"] = 1.0

                if "top_p" in data:
                    logger.warning(
                        f"MG's o3 series models do not support top_p parameter, ignored: {data['top_p']}"
                    )
                    # remove top_p parameter from data
                    data = (
                        data.copy()
                    )  # create data copy to avoid modifying original data
                    data.pop("top_p", None)

            # call MedGPT API and collect response
            response_data = {
                "thinking1": "",
                "thinking2": "",
                "content": "",
                "thinking_time": 0,
            }

            # iterate through streaming response
            complete_data = None
            for event in self._iterate_medgpt_stream_events(
                sessionid, user_message, messages
            ):
                if event["type"] == "complete":
                    complete_data = event["data"]
                    break

            if not complete_data:
                # if no complete data, use collected data
                complete_data = response_data

            # generate OpenAI compatible response format
            enable_thinking = data.get("enable_thinking", False)

            # determine final content
            final_content = complete_data.get("content", "")

            # if enable thinking process, add thinking process to content
            if enable_thinking:
                thinking_parts = []
                thinking1 = complete_data.get("thinking1")
                thinking2 = complete_data.get("thinking2")

                if thinking1:
                    thinking_parts.append(f"Thinking process 1:\n{thinking1}")
                if thinking2:
                    thinking_parts.append(f"Thinking process 2:\n{thinking2}")

                if thinking_parts:
                    final_content = "\n\n".join(
                        thinking_parts + [f"Response:\n{final_content}"]
                    )

            # if enable reference document and have RAG data, add reference document information
            if is_add_rag_doc and complete_data.get("rag_data"):
                reference_text = self._format_reference_data(
                    complete_data.get("rag_data")
                )
                if reference_text:
                    final_content += reference_text

            # build response
            response = {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.model,
                "service_tier": None,
                "system_fingerprint": None,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": final_content,
                            "function_call": None,
                            "tool_calls": None,
                            "refusal": None,
                            "annotations": None,
                            "audio": None,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                    "completion_tokens_details": None,
                    "prompt_tokens_details": None,
                },
            }

            # if have RAG data, add to response
            if complete_data.get("rag_data"):
                # add RAG data to search_results field
                response["choices"][0]["message"]["search_results"] = complete_data.get(
                    "rag_data"
                )

            return response

        except Exception as e:
            # handle exception
            logger.error(f"process MedGPT chat completion request error: {e}")

            # if exception is APIError type, rethrow to external processor
            if isinstance(e, APIError):
                raise e

            # for other types of exceptions, create new APIError
            error_message = str(e)
            status_code = 500
            error_type = "api_upstream_error"

            raise APIError(
                message=error_message,
                status_code=status_code,
                error_type=error_type,
                error_detail={"exception_type": e.__class__.__name__},
            )

    def process_chat_completion_stream(
        self, data: Dict[str, Any]
    ) -> Generator[str, None, None]:
        """Process streaming chat completion request, compatible with OpenAI format"""
        try:
            # Extract messages and parameters from request
            messages = data.get("messages", [])

            # Extract user message
            user_message = None
            for msg in reversed(messages):  # from latest message to previous
                if msg.get("role") == "user":
                    user_content = msg.get("content")
                    # check if it's multimodal content
                    if isinstance(user_content, list):
                        # extract text content
                        extracted_text = ""
                        for item in user_content:
                            if (
                                isinstance(item, dict)
                                and item.get("type") == "text"
                                and "text" in item
                            ):
                                extracted_text += item["text"]
                        user_message = extracted_text
                    else:
                        user_message = user_content
                    break

            if not user_message:
                raise APIError(
                    message="user message not found",
                    status_code=400,
                    error_type="invalid_request_error",
                    error_detail={"reason": "user message not found"},
                )

            # generate session ID (first get from data, then get from extra_body, then generate default value)
            sessionid = data.get("sessionid")
            if (
                not sessionid
                and "extra_body" in data
                and isinstance(data["extra_body"], dict)
            ):
                sessionid = data["extra_body"].get("sessionid")
            if not sessionid:
                sessionid = (
                    f"wyx_api_{int(time.time())}_{random.randint(100000, 999999)}"
                )

            # get whether to add reference document parameter, default is True
            is_add_rag_doc = data.get("is_add_rag_doc", True)

            # o3 series model parameter restrictions
            if self.is_o3:
                if "temperature" in data and data["temperature"] != 1.0:
                    logger.warning(
                        f"MG's o3 series model does not support custom temperature value {data['temperature']}, using default value 1.0"
                    )
                    # force set temperature to 1.0
                    data = (
                        data.copy()
                    )  # create data copy to avoid modifying original data
                    data["temperature"] = 1.0

                if "top_p" in data:
                    logger.warning(
                        f"MG's o3 series models do not support top_p parameter, ignored: {data['top_p']}"
                    )
                    # remove top_p parameter from data
                    data = (
                        data.copy()
                    )  # create data copy to avoid modifying original data
                    data.pop("top_p", None)

            # whether to enable thinking process
            enable_thinking = data.get("enable_thinking", False)

            # define chunk ID and creation time
            chunk_id = f"chatcmpl-{int(time.time())}"
            created_time = int(time.time())

            # create helper function for streaming chunk
            def create_chunk(delta=None, finish_reason=None):
                """create formatted streaming chunk"""
                if delta is None:
                    delta = {}

                chunk = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": self.model,
                    "service_tier": None,
                    "system_fingerprint": None,
                    "choices": [
                        {"index": 0, "delta": delta, "finish_reason": finish_reason}
                    ],
                }
                return json.dumps(chunk, ensure_ascii=False)

            # send first chunk, include role: assistant
            yield create_chunk(delta={"role": "assistant"})

            # status tracking
            is_thinking = False
            thinking_header_sent = False
            rag_data_cache = None  # cache RAG data for last add reference document

            # iterate through MedGPT streaming response
            for event in self._iterate_medgpt_stream_events(
                sessionid, user_message, messages
            ):
                try:
                    event_type = event["type"]
                    event_data = event["data"]

                    # process thinking process
                    if enable_thinking and (
                        event_type == "thinking1" or event_type == "thinking2"
                    ):
                        # if thinking process start and mode not switched, send mode switch
                        if not is_thinking:
                            is_thinking = True
                            # send thinking role chunk
                            yield create_chunk(delta={"role": "thinking"})

                        # if enable thinking mode, send thinking header
                        if not thinking_header_sent:
                            thinking_header_sent = True
                            header = f"Thinking process {event_type[-1]}:\n"
                            yield create_chunk(delta={"content": header})

                        # send thinking content
                        yield create_chunk(delta={"content": event_data})

                    # process content return
                    elif event_type == "content":
                        # if thinking, switch back to answer mode
                        if is_thinking:
                            is_thinking = False
                            thinking_header_sent = False

                            # send mode switch
                            yield create_chunk(delta={"role": "assistant"})

                            # if enable thinking process, send answer prefix
                            if enable_thinking:
                                yield create_chunk(delta={"content": "\n\nResponse:\n"})

                        # send content chunk
                        yield create_chunk(delta={"content": event_data})

                    # process RAG data
                    elif event_type == "rag_data" and event_data:
                        # cache RAG data
                        rag_data_cache = event_data
                        # send RAG data as search_results
                        yield create_chunk(delta={"search_results": event_data})

                    # process complete event
                    elif event_type == "complete":
                        # if enable reference document, send reference document information before end
                        if is_add_rag_doc and rag_data_cache:
                            reference_text = self._format_reference_data(rag_data_cache)
                            if reference_text:
                                yield create_chunk(delta={"content": reference_text})

                        # send final end chunk
                        yield create_chunk(finish_reason="stop")

                except Exception as e:
                    logger.error(f"generate streaming chunk error: {e}")
                    # if process single event error, continue to process next event
                    continue

        except Exception as e:
            # handle exception
            logger.error(f"process MedGPT streaming chat completion request error: {e}")
            # return error response
            error_message = f"error: {str(e)}"
            yield create_chunk(delta={"content": error_message}, finish_reason="error")

    def process_completion(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """process text completion request - convert it to chat completion request"""
        # convert completion request to chat completion format
        prompt = data.get("prompt", "")
        stream = data.get("stream", False)
        messages = [{"role": "user", "content": prompt}]

        # if stream request, return stream related structure, but not call stream method
        if stream:
            logger.info(
                "MGAdapter: stream text completion request will be handled by main.py"
            )
            return {
                "id": f"cmpl-{int(time.time())}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": self.model,
                "choices": [
                    {"text": "", "index": 0, "logprobs": None, "finish_reason": None}
                ],
                "usage": {
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                },
                "service_tier": None,
                "system_fingerprint": None,
            }

        # o3 series model parameter restrictions
        if self.is_o3:
            if "temperature" in data and data["temperature"] != 1.0:
                logger.warning(
                    f"MG's o3 series model does not support custom temperature value {data['temperature']}, using default value 1.0"
                )
                data["temperature"] = 1.0

            if "top_p" in data:
                logger.warning(
                    f"MG's o3 series models do not support top_p parameter, ignored: {data['top_p']}"
                )
                # remove top_p parameter
                data.pop("top_p", None)

        chat_data = {
            "messages": messages,
            "temperature": data.get("temperature", 0.7),
            "max_tokens": data.get("max_tokens", 8192),
            "stream": False,
            "enable_thinking": data.get("enable_thinking", False),
            "is_add_rag_doc": data.get("is_add_rag_doc", True),
        }

        # add top_p parameter only if it's not o3 model
        if not self.is_o3 and "top_p" in data:
            chat_data["top_p"] = data["top_p"]

        # pass sessionid if it exists (first get from data, then get from extra_body)
        if "sessionid" in data:
            chat_data["sessionid"] = data["sessionid"]
        elif (
            "extra_body" in data
            and isinstance(data["extra_body"], dict)
            and "sessionid" in data["extra_body"]
        ):
            chat_data["sessionid"] = data["extra_body"]["sessionid"]

        # get chat completion response
        chat_response = self.process_chat_completion(chat_data)

        # convert to completion format
        completion_response = {
            "id": chat_response.get("id", ""),
            "object": "text_completion",
            "created": chat_response.get("created", 0),
            "model": self.model,
            "choices": [
                {
                    "text": chat_response.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", ""),
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": chat_response.get("choices", [{}])[0].get(
                        "finish_reason", "stop"
                    ),
                }
            ],
            "usage": chat_response.get("usage", {}),
            "service_tier": None,
            "system_fingerprint": None,
        }

        return completion_response

    def process_completion_stream(
        self, data: Dict[str, Any]
    ) -> Generator[str, None, None]:
        """process streaming text completion request - convert it to streaming chat completion request"""
        # convert completion request to chat completion streaming format
        prompt = data.get("prompt", "")
        messages = [{"role": "user", "content": prompt}]

        # o3 series model parameter restrictions
        if self.is_o3:
            if "temperature" in data and data["temperature"] != 1.0:
                logger.warning(
                    f"MG's o3 series model streaming completion request does not support custom temperature value {data['temperature']}, using default value 1.0"
                )
                data["temperature"] = 1.0

            if "top_p" in data:
                logger.warning(
                    f"MG's o3 series models do not support top_p parameter, ignored: {data['top_p']}"
                )
                # remove top_p parameter
                data.pop("top_p", None)

        chat_data = {
            "messages": messages,
            "temperature": data.get("temperature", 0.7),
            "max_tokens": data.get("max_tokens", 8192),
            "stream": True,
            "enable_thinking": data.get("enable_thinking", False),
            "is_add_rag_doc": data.get("is_add_rag_doc", True),
        }

        # add top_p parameter only if it's not o3 model
        if not self.is_o3 and "top_p" in data:
            chat_data["top_p"] = data["top_p"]

        # pass sessionid if it exists (first get from data, then get from extra_body)
        if "sessionid" in data:
            chat_data["sessionid"] = data["sessionid"]
        elif (
            "extra_body" in data
            and isinstance(data["extra_body"], dict)
            and "sessionid" in data["extra_body"]
        ):
            chat_data["sessionid"] = data["extra_body"]["sessionid"]

        # reuse streaming chat completion method result
        for chunk_str in self.process_chat_completion_stream(chat_data):
            try:
                chat_chunk = json.loads(chunk_str)

                # convert to completion streaming format
                completion_chunk = {
                    "id": chat_chunk.get("id", ""),
                    "object": "text_completion.chunk",
                    "created": chat_chunk.get("created", 0),
                    "model": chat_chunk.get("model", self.model),
                    "choices": [
                        {
                            "text": chat_chunk.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", ""),
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": chat_chunk.get("choices", [{}])[0].get(
                                "finish_reason", None
                            ),
                        }
                    ],
                    "service_tier": None,
                    "system_fingerprint": None,
                }

                yield json.dumps(completion_chunk, ensure_ascii=False)

            except Exception as e:
                logger.error(
                    f"serialize completion data error: {e}, using simplified structure"
                )
                # simplified emergency structure
                simple_chunk = {
                    "id": "simple_" + str(int(time.time())),
                    "object": "text_completion.chunk",
                    "model": self.model,
                    "choices": [{"text": "", "index": 0}],
                    "service_tier": None,
                    "system_fingerprint": None,
                }
                yield json.dumps(simple_chunk, ensure_ascii=False)


class GeminiAdapter:
    """Gemini API adapter - adapts Google Gemini API format to OpenAI format"""

    def __init__(self, config):
        self.api_key = config.get("api_key")
        self.api_base = config.get("api_base")
        self.model = config.get("model")
        self.publisher = config.get("publisher", "google")
        self.location = config.get("location", "us")
        self.project = config.get("project", "cognition")

        # model capabilities
        self.capabilities = config.get("capabilities", ["text"])
        self.is_multimodal = (
            "image" in self.capabilities or "video" in self.capabilities
        )

        logger.info(
            f"initialize Gemini adapter: {self.model}, multimodal support: {self.is_multimodal}"
        )

    def _get_api_url(self, stream=False):
        """Build Gemini API URL"""
        endpoint = "streamGenerateContent" if stream else "generateContent"
        url = f"{self.api_base}/v1/projects/{self.project}/locations/{self.location}/publishers/{self.publisher}/models/{self.model}:{endpoint}"
        return url

    def _get_headers(self):
        """Get headers for Gemini API request"""
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _openai_to_gemini_messages(self, messages):
        """Convert OpenAI message format to Gemini format"""
        gemini_contents = []

        for msg in messages:
            role = msg.get("role")
            content = msg.get("content")

            # map role
            if role == "system":
                gemini_role = "user"  # Gemini has no system role, use user and add mark
                system_prefix = "System instruction: "
                if isinstance(content, str):
                    content = system_prefix + content
                elif isinstance(content, list):
                    # for multimodal content, add prefix to text part
                    for i, part in enumerate(content):
                        if part.get("type") == "text":
                            content[i]["text"] = system_prefix + part["text"]
                            break
            else:
                gemini_role = "user" if role == "user" else "model"

            # build content
            gemini_parts = []
            if isinstance(content, str):
                gemini_parts.append({"text": content})
            elif isinstance(content, list):
                # process multimodal content
                for item in content:
                    if item.get("type") == "text":
                        gemini_parts.append({"text": item.get("text", "")})
                    elif item.get("type") == "image_url":
                        # process image URL
                        image_url = item.get("image_url", {}).get("url", "")
                        if image_url:
                            gemini_parts.append(
                                {
                                    "inline_data": {
                                        "mime_type": "image/jpeg",  # assume JPEG format
                                        "data": image_url,  # note: Gemini may need base64 encoding, here simplified processing
                                    }
                                }
                            )

            gemini_contents.append({"role": gemini_role, "parts": gemini_parts})

        return gemini_contents

    def _gemini_to_openai_response(self, gemini_response, request_data):
        """Convert Gemini response to OpenAI format"""
        try:
            # extract Gemini response content
            text_content = ""
            if "candidates" in gemini_response:
                for candidate in gemini_response.get("candidates", []):
                    content = candidate.get("content", {})
                    parts = content.get("parts", [])
                    for part in parts:
                        if "text" in part:
                            text_content += part["text"]

            # build OpenAI format response
            openai_response = {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.model,
                "service_tier": None,
                "system_fingerprint": None,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": text_content,
                            "function_call": None,
                            "tool_calls": None,
                            "refusal": None,
                            "annotations": None,
                            "audio": None,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                    "completion_tokens_details": None,
                    "prompt_tokens_details": None,
                },
            }

            return openai_response

        except Exception as e:
            logger.error(f"convert Gemini response error: {e}")
            raise APIError(
                message=f"convert Gemini response failed: {str(e)}",
                status_code=500,
                error_type="parsing_error",
                error_detail={"exception_type": e.__class__.__name__},
            )

    def process_chat_completion(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """process chat completion request, compatible with OpenAI format"""
        try:
            # extract messages and parameters from request
            messages = data.get("messages", [])
            stream = data.get("stream", False)

            # if request is streaming, return streaming structure, but not call streaming method
            if stream:
                logger.info(
                    "GeminiAdapter: streaming request will be handled by main.py"
                )
                return {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": self.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "function_call": None,
                                "tool_calls": None,
                                "refusal": None,
                                "annotations": None,
                                "audio": None,
                            },
                            "finish_reason": None,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "total_tokens": None,
                        "completion_tokens_details": None,
                        "prompt_tokens_details": None,
                    },
                    "service_tier": None,
                    "system_fingerprint": None,
                }

            # convert to Gemini format
            gemini_contents = self._openai_to_gemini_messages(messages)

            # prepare request data
            request_payload = {
                "contents": gemini_contents,
                "generationConfig": {
                    "temperature": data.get("temperature", 0.7),
                    "topP": data.get("top_p", 1.0),
                    "maxOutputTokens": data.get("max_tokens", 8192),
                },
            }

            # send request to Gemini API
            response = requests.post(
                self._get_api_url(stream=False),
                headers=self._get_headers(),
                json=request_payload,
            )

            # check response status
            if response.status_code != 200:
                raise APIError(
                    message=f"Gemini API request failed: {response.text}",
                    status_code=response.status_code,
                    error_type="api_upstream_error",
                    upstream_error=response.text,
                )

            # parse response
            gemini_response = response.json()

            # convert to OpenAI format
            return self._gemini_to_openai_response(gemini_response, data)

        except Exception as e:
            # handle exception
            logger.error(f"process Gemini chat completion request error: {e}")

            # if exception is APIError type, rethrow to external processor
            if isinstance(e, APIError):
                raise e

            # for other types of exceptions, create new APIError
            error_message = str(e)
            status_code = 500
            error_type = "api_upstream_error"

            raise APIError(
                message=error_message,
                status_code=status_code,
                error_type=error_type,
                error_detail={"exception_type": e.__class__.__name__},
            )

    def process_chat_completion_stream(
        self, data: Dict[str, Any]
    ) -> Generator[str, None, None]:
        """process streaming chat completion request, compatible with OpenAI format"""
        try:
            # extract messages and parameters from request
            messages = data.get("messages", [])

            # convert to Gemini format
            gemini_contents = self._openai_to_gemini_messages(messages)

            # prepare request data
            request_payload = {
                "contents": gemini_contents,
                "generationConfig": {
                    "temperature": data.get("temperature", 0.7),
                    "topP": data.get("top_p", 1.0),
                    "maxOutputTokens": data.get("max_tokens", 8192),
                },
            }

            # send streaming request to Gemini API
            response = requests.post(
                self._get_api_url(stream=True),
                headers=self._get_headers(),
                json=request_payload,
                stream=True,
            )

            # check response status
            if response.status_code != 200:
                error_text = response.text
                raise APIError(
                    message=f"Gemini streaming API request failed: {error_text}",
                    status_code=response.status_code,
                    error_type="api_upstream_error",
                    upstream_error=error_text,
                )

            # define chunk ID and creation time
            chunk_id = f"chatcmpl-{int(time.time())}"
            created_time = int(time.time())

            # first send role mark
            initial_chunk = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created_time,
                "model": self.model,
                "service_tier": None,
                "system_fingerprint": None,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                ],
            }
            yield json.dumps(initial_chunk, ensure_ascii=False)

            # iterate through streaming response
            accumulated_text = ""
            finish_reason = None  # initialize finish reason variable

            for line in response.iter_lines():
                if line:
                    try:
                        # process Gemini response format - remove "data: " prefix
                        line_str = line.decode("utf-8")
                        if line_str.startswith("data: "):
                            line_str = line_str[6:]  # remove "data: " prefix

                        # parse response line
                        chunk_data = json.loads(line_str)
                        logger.debug(
                            f"Gemini streaming response line: {line_str[:200]}..."
                        )

                        # extract text content
                        text_content = ""
                        if "candidates" in chunk_data:
                            for candidate in chunk_data.get("candidates", []):
                                content = candidate.get("content", {})
                                parts = content.get("parts", [])
                                for part in parts:
                                    if "text" in part:
                                        text_content += part["text"]

                                # check if finished
                                if "finishReason" in candidate:
                                    if candidate["finishReason"] == "STOP":
                                        finish_reason = "stop"
                                    else:
                                        finish_reason = candidate[
                                            "finishReason"
                                        ].lower()

                        # determine incremental content
                        delta_text = text_content[len(accumulated_text) :]
                        accumulated_text = text_content

                        # create OpenAI compatible chunk
                        if delta_text:
                            chunk = {
                                "id": chunk_id,
                                "object": "chat.completion.chunk",
                                "created": created_time,
                                "model": self.model,
                                "service_tier": None,
                                "system_fingerprint": None,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": delta_text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield json.dumps(chunk, ensure_ascii=False)

                        # if finished, send final chunk
                        if finish_reason:
                            final_chunk = {
                                "id": chunk_id,
                                "object": "chat.completion.chunk",
                                "created": created_time,
                                "model": self.model,
                                "service_tier": None,
                                "system_fingerprint": None,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": finish_reason,
                                    }
                                ],
                            }
                            yield json.dumps(final_chunk, ensure_ascii=False)
                            break  # end streaming processing

                    except json.JSONDecodeError as e:
                        logger.warning(
                            f"cannot parse Gemini streaming response line: {line} - error: {e}"
                        )
                        continue
                    except Exception as e:
                        logger.error(
                            f"process Gemini streaming response line error: {e}"
                        )
                        continue

            # ensure sending final finish mark (if not sent)
            if finish_reason is None:
                final_chunk = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": self.model,
                    "service_tier": None,
                    "system_fingerprint": None,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield json.dumps(final_chunk, ensure_ascii=False)

        except Exception as e:
            # handle exception
            logger.error(f"process Gemini streaming chat completion request error: {e}")
            error_message = f"Gemini streaming API request failed: {str(e)}"

            # create error response chunk
            error_chunk = {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": self.model,
                "service_tier": None,
                "system_fingerprint": None,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": error_message},
                        "finish_reason": "error",
                    }
                ],
            }
            yield json.dumps(error_chunk, ensure_ascii=False)

    def process_completion(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """process text completion request - convert it to chat completion request"""
        # convert completion request to chat completion format
        prompt = data.get("prompt", "")
        stream = data.get("stream", False)
        messages = [{"role": "user", "content": prompt}]

        # if stream request, return stream related structure, but not call stream method
        if stream:
            logger.info(
                "GeminiAdapter: streaming text completion request will be handled by main.py"
            )
            return {
                "id": f"cmpl-{int(time.time())}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": self.model,
                "choices": [
                    {"text": "", "index": 0, "logprobs": None, "finish_reason": None}
                ],
                "usage": {
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                },
                "service_tier": None,
                "system_fingerprint": None,
            }

        chat_data = {
            "messages": messages,
            "temperature": data.get("temperature", 0.7),
            "top_p": data.get("top_p", 1.0),
            "max_tokens": data.get("max_tokens", 8192),
            "stream": False,
        }

        # get chat completion response
        chat_response = self.process_chat_completion(chat_data)

        # convert to completion format
        completion_response = {
            "id": chat_response.get("id", ""),
            "object": "text_completion",
            "created": chat_response.get("created", 0),
            "model": self.model,
            "choices": [
                {
                    "text": chat_response.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", ""),
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": chat_response.get("choices", [{}])[0].get(
                        "finish_reason", "stop"
                    ),
                }
            ],
            "usage": chat_response.get("usage", {}),
            "service_tier": None,
            "system_fingerprint": None,
        }

        return completion_response

    def process_completion_stream(
        self, data: Dict[str, Any]
    ) -> Generator[str, None, None]:
        """process streaming text completion request - convert it to streaming chat completion request"""
        # convert completion request to chat completion streaming format
        prompt = data.get("prompt", "")
        messages = [{"role": "user", "content": prompt}]

        chat_data = {
            "messages": messages,
            "temperature": data.get("temperature", 0.7),
            "top_p": data.get("top_p", 1.0),
            "max_tokens": data.get("max_tokens", 8192),
            "stream": True,
        }

        # reuse streaming chat completion method result
        for chunk_str in self.process_chat_completion_stream(chat_data):
            try:
                chat_chunk = json.loads(chunk_str)

                # convert to completion streaming format
                completion_chunk = {
                    "id": chat_chunk.get("id", ""),
                    "object": "text_completion.chunk",
                    "created": chat_chunk.get("created", 0),
                    "model": chat_chunk.get("model", self.model),
                    "choices": [
                        {
                            "text": chat_chunk.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", ""),
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": chat_chunk.get("choices", [{}])[0].get(
                                "finish_reason", None
                            ),
                        }
                    ],
                    "service_tier": None,
                    "system_fingerprint": None,
                }

                yield json.dumps(completion_chunk, ensure_ascii=False)

            except Exception as e:
                logger.error(
                    f"serialize completion data error: {e}, using simplified structure"
                )
                # simplified emergency structure
                simple_chunk = {
                    "id": "simple_" + str(int(time.time())),
                    "object": "text_completion.chunk",
                    "model": self.model,
                    "choices": [{"text": "", "index": 0}],
                    "service_tier": None,
                    "system_fingerprint": None,
                }
                yield json.dumps(simple_chunk, ensure_ascii=False)


def get_adapter(model_name):
    """Get adapter for specified model"""
    try:
        # check if it's MedGPT model (MGAdapter)
        if model_name.lower().startswith("medgpt") or model_name.lower().startswith(
            "mg"
        ):
            logger.info(
                f"use MedGPT adapter (MGAdapter) to process model: {model_name}"
            )
            config = get_current_config(model_name)
            return MGAdapter(config)

        # check if it's Gemini model (GeminiAdapter)
        if model_name.lower().startswith("gemini"):
            logger.info(
                f"use Gemini adapter (GeminiAdapter) to process model: {model_name}"
            )
            config = get_current_config(model_name)
            return GeminiAdapter(config)

        # default use standard OpenAI library ModelAdapter
        logger.info(
            f"use standard model adapter (ModelAdapter) to process model: {model_name}"
        )
        config = get_current_config(model_name)
        return ModelAdapter(config)

    except KeyError as e:
        logger.error(
            f"get model adapter failed, no configuration found for model: {model_name}. Error: {e}"
        )
        # main.py handles adapter not found by raising APIError("Model not supported", 400)
        return None
    except Exception as e:
        logger.error(
            f"unknown error occurred when initializing adapter for model {model_name}: {e} ({e.__class__.__name__})"
        )
        return None
