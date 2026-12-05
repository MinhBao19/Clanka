"""JSON requests for remote decision providers."""

import json
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post_json(opener, endpoint, body, *, api_key, timeout, provider, error_type):
    request = Request(
        endpoint,
        data=json.dumps(body, allow_nan=False, separators=(",", ":")).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        exc.close()
        raise error_type(f"{provider} provider returned HTTP {exc.code}.") from None
    except URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise error_type(f"The {provider} request timed out.") from None
        raise error_type(f"The {provider} endpoint is unreachable.") from None
    except TimeoutError:
        raise error_type(f"The {provider} request timed out.") from None
    except (OSError, HTTPException):
        raise error_type(f"The {provider} connection failed.") from None
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise error_type(f"The {provider} provider returned invalid JSON.") from None
