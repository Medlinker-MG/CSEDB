from flask import Flask, request, Response
from model_adapters import get_adapter
from error_handler import handle_error, APIError
from config import CONFIGS
import json
import argparse

app = Flask(__name__)
# config JSON response, ensure non-ASCII characters are not escaped
app.config["JSON_AS_ASCII"] = False


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    try:
        data = request.json
        model = data.get("model", "qwen-max")
        stream = data.get("stream", False)

        # print request data, especially extra_body field
        extra_body = data.get("extra_body", {})
        print(
            f"chat_completions request: model={model}, stream={stream}, extra_body={extra_body}"
        )

        # get adapter
        adapter = get_adapter(model)
        if not adapter:
            raise APIError("Model not supported", 400)

        # process request
        if stream:
            # streaming response processing
            def generate():
                try:
                    for chunk in adapter.process_chat_completion_stream(data):
                        if chunk:
                            # ensure JSON data integrity
                            try:
                                # verify if it's a complete JSON object
                                json_obj = json.loads(chunk)
                                # re-serialize to ensure correct format, and non-escaped Chinese characters
                                formatted_chunk = json.dumps(
                                    json_obj, ensure_ascii=False
                                )
                                yield f"data: {formatted_chunk}\n\n"
                            except json.JSONDecodeError:
                                print(f"skip incomplete JSON data: {chunk[:50]}...")

                    # end mark
                    yield "data: [DONE]\n\n"
                except APIError as e:
                    # return detailed API error information
                    error_response = {
                        "error": {
                            "message": e.message,
                            "type": e.error_type,
                            "code": e.status_code,
                        }
                    }

                    # add detailed error information
                    if e.error_detail:
                        error_response["error"]["detail"] = e.error_detail

                    # add upstream error
                    if e.upstream_error:
                        error_response["error"]["upstream_error"] = e.upstream_error

                    error_json = json.dumps(error_response, ensure_ascii=False)
                    yield f"data: {error_json}\n\n"
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    # handle other unknown exceptions
                    error_json = json.dumps(
                        {
                            "error": {
                                "message": str(e),
                                "type": "server_error",
                                "code": 500,
                                "detail": {"error_class": e.__class__.__name__},
                            }
                        },
                        ensure_ascii=False,
                    )
                    yield f"data: {error_json}\n\n"
                    yield "data: [DONE]\n\n"

            response = Response(generate(), mimetype="text/event-stream")
            # add cache control and CORS headers
            response.headers.add("Cache-Control", "no-cache")
            response.headers.add("Connection", "keep-alive")
            response.headers.add("X-Accel-Buffering", "no")
            response.headers.add("Access-Control-Allow-Origin", "*")
            return response
        else:
            # non-streaming response, ensure Chinese characters are not escaped
            response_data = adapter.process_chat_completion(data)
            return (
                json.dumps(response_data, ensure_ascii=False, indent=2),
                200,
                {"Content-Type": "application/json; charset=utf-8"},
            )
    except APIError as e:
        return handle_error(e)
    except Exception as e:
        return handle_error(APIError(str(e), 500))


@app.route("/v1/completions", methods=["POST"])
def completions():
    try:
        data = request.json
        model = data.get("model", "qwen-max")
        stream = data.get("stream", False)

        # get adapter
        adapter = get_adapter(model)
        if not adapter:
            raise APIError("Model not supported", 400)

        # process request
        if stream:
            # streaming response processing
            def generate():
                try:
                    for chunk in adapter.process_completion_stream(data):
                        if chunk:
                            try:
                                # verify if it's a complete JSON object
                                json_obj = json.loads(chunk)
                                # re-serialize to ensure correct format, and non-escaped Chinese characters
                                formatted_chunk = json.dumps(
                                    json_obj, ensure_ascii=False
                                )
                                yield f"data: {formatted_chunk}\n\n"
                            except json.JSONDecodeError:
                                print(f"skip incomplete JSON data: {chunk[:50]}...")
                    yield "data: [DONE]\n\n"
                except APIError as e:
                    # return detailed API error information
                    error_response = {
                        "error": {
                            "message": e.message,
                            "type": e.error_type,
                            "code": e.status_code,
                        }
                    }

                    # add detailed error information
                    if e.error_detail:
                        error_response["error"]["detail"] = e.error_detail

                    # add upstream error
                    if e.upstream_error:
                        error_response["error"]["upstream_error"] = e.upstream_error

                    error_json = json.dumps(error_response, ensure_ascii=False)
                    yield f"data: {error_json}\n\n"
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    # handle other unknown exceptions
                    error_json = json.dumps(
                        {
                            "error": {
                                "message": str(e),
                                "type": "server_error",
                                "code": 500,
                                "detail": {"error_class": e.__class__.__name__},
                            }
                        },
                        ensure_ascii=False,
                    )
                    yield f"data: {error_json}\n\n"
                    yield "data: [DONE]\n\n"

            response = Response(generate(), mimetype="text/event-stream")
            # add cache control and CORS headers
            response.headers.add("Cache-Control", "no-cache")
            response.headers.add("Connection", "keep-alive")
            response.headers.add("X-Accel-Buffering", "no")
            response.headers.add("Access-Control-Allow-Origin", "*")
            return response
        else:
            # non-streaming response, ensure Chinese characters are not escaped
            response_data = adapter.process_completion(data)
            return (
                json.dumps(response_data, ensure_ascii=False, indent=2),
                200,
                {"Content-Type": "application/json; charset=utf-8"},
            )
    except APIError as e:
        return handle_error(e)
    except Exception as e:
        return handle_error(APIError(str(e), 500))


@app.route("/v1/models", methods=["GET"])
def list_models():
    try:
        models = []
        for model_id, config in CONFIGS.items():
            model_data = {
                "id": model_id,
                "object": "model",
                "created": 1677610602,
                "owned_by": "one-api",
            }
            # Include capabilities information if available
            if "capabilities" in config:
                model_data["capabilities"] = config["capabilities"]
            models.append(model_data)

        response_data = {"object": "list", "data": models}
        return Response(
            json.dumps(response_data, ensure_ascii=False, indent=2),
            content_type="application/json; charset=utf-8",
        )
    except Exception as e:
        return handle_error(APIError(str(e), 500))



if __name__ == "__main__":
    # set command line argument parsing
    parser = argparse.ArgumentParser(description="Run the Flask API server.")
    parser.add_argument(
        "--port", type=int, default=5000, help="Port to run the server on"
    )
    args = parser.parse_args()

    # run application using specified port
    app.run(debug=True, host="0.0.0.0", port=args.port)
