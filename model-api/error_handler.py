from flask import Response
import json


class APIError(Exception):
    """Custom API error class"""

    def __init__(
        self,
        message,
        status_code=400,
        error_type="api_error",
        upstream_error=None,
        upstream_response=None,
        error_detail=None,
    ):
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.upstream_error = upstream_error  # upstream API original error information
        self.upstream_response = upstream_response  # upstream API complete response
        self.error_detail = error_detail  # detailed error information
        super().__init__(self.message)


def handle_error(error):
    """unified error handling function"""
    if isinstance(error, APIError):
        response = {
            "error": {
                "message": error.message,
                "type": error.error_type,
                "code": error.status_code,
            }
        }

        # add detailed error information (if any)
        if error.error_detail:
            response["error"]["detail"] = error.error_detail

        # add upstream API error information (if any)
        if error.upstream_error:
            try:
                if isinstance(error.upstream_error, str):
                    # try to parse JSON string
                    upstream_json = json.loads(error.upstream_error)
                    response["error"]["upstream_error"] = upstream_json
                else:
                    response["error"]["upstream_error"] = error.upstream_error
            except json.JSONDecodeError:
                # if not JSON, add as string
                response["error"]["upstream_error"] = str(error.upstream_error)

        # add upstream API response (if any and not too large)
        if error.upstream_response and len(str(error.upstream_response)) < 5000:
            response["error"]["upstream_response"] = error.upstream_response

        # use custom response to ensure Chinese characters are not escaped
        json_response = json.dumps(response, ensure_ascii=False, indent=2)
        return Response(
            json_response,
            status=error.status_code,
            content_type="application/json; charset=utf-8",
        )
    else:
        # handle unknown error
        response = {
            "error": {
                "message": str(error),
                "type": "server_error",
                "code": 500,
                "detail": {
                    "error_class": error.__class__.__name__,
                    "error_args": [str(arg) for arg in error.args]
                    if hasattr(error, "args")
                    else [],
                },
            }
        }
        # use custom response to ensure Chinese characters are not escaped
        json_response = json.dumps(response, ensure_ascii=False, indent=2)
        return Response(
            json_response, status=500, content_type="application/json; charset=utf-8"
        )
