"""System One-compatible Jev client for bounded planning decisions."""

import json
import math
import os
from collections.abc import Mapping
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


_DEFAULT_BASE_URL = "https://api.typesafe.ai"
_QUESTION_ID = "decision"


class JevError(RuntimeError):
    """Jev is unavailable or returned an answer the planner cannot use."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class JevChooser:
    """Ask the configured Jev provider to return one declared option."""

    def __init__(
        self, api_key: str | None = None, *, model: str | None = None, timeout: float = 10.0
    ):
        self._api_key = (api_key if api_key is not None else os.getenv("TYPESAFE_API_KEY", "")).strip()
        if not self._api_key:
            raise JevError("Set TYPESAFE_API_KEY to use live Jev decisions.")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Jev timeout must be positive and finite.")
        base_url = urlsplit(os.getenv("TYPESAFE_BASE_URL", "").strip() or _DEFAULT_BASE_URL)
        if (base_url.scheme != "https" or not base_url.hostname
                or base_url.username is not None or base_url.query or base_url.fragment):
            raise JevError("TYPESAFE_BASE_URL must be an HTTPS base URL without credentials, a query, or a fragment.")
        self._endpoint = urlunsplit(base_url._replace(path=base_url.path.rstrip("/") + "/v1/systemone"))
        self._model = model or os.getenv("TYPESAFE_JEV_MODEL") or "jev-latest"
        self._timeout = timeout
        self._opener = build_opener(_NoRedirect())

    def __call__(self, context: dict, question: str, options: Mapping[str, str]) -> str:
        if not 2 <= len(options) <= 255:
            raise JevError("A Jev choice must have between 2 and 255 declared options.")

        body = {
            "state": context,
            "model": self._model,
            "questions": {
                _QUESTION_ID: {
                    "type": "choice",
                    "instructions": question,
                    "criteria": dict(options),
                }
            },
        }
        request = Request(
            self._endpoint,
            data=json.dumps(body, allow_nan=False, separators=(",", ":")).encode(),
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                payload = json.load(response)
        except HTTPError as exc:
            exc.close()
            raise JevError(f"Jev provider returned HTTP {exc.code}.") from None
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise JevError("The Jev request timed out.") from None
            raise JevError("The Jev endpoint is unreachable.") from None
        except TimeoutError:
            raise JevError("The Jev request timed out.") from None
        except (OSError, HTTPException):
            raise JevError("The Jev connection failed.") from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise JevError("The Jev provider returned invalid JSON.") from None

        try:
            answer = payload["answers"][_QUESTION_ID]
            choice = answer["choice"]
            if answer["type"] == "choice" and isinstance(choice, str) and choice in options:
                return choice
        except (KeyError, TypeError):
            pass
        raise JevError("The Jev provider did not return a declared choice.")
