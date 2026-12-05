"""System One-compatible Jev client for bounded planning decisions."""

import math
import os
from collections.abc import Mapping
from urllib.parse import urlsplit, urlunsplit
from urllib.request import build_opener

from ._http import NoRedirect, post_json


_DEFAULT_BASE_URL = "https://api.typesafe.ai"
_QUESTION_ID = "decision"


class JevError(RuntimeError):
    """Jev is unavailable or returned an answer the planner cannot use."""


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
        self._opener = build_opener(NoRedirect())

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
        payload = post_json(
            self._opener, self._endpoint, body, api_key=self._api_key, timeout=self._timeout,
            provider="Jev", error_type=JevError,
        )

        try:
            answer = payload["answers"][_QUESTION_ID]
            choice = answer["choice"]
            if answer["type"] == "choice" and isinstance(choice, str) and choice in options:
                return choice
        except (KeyError, TypeError):
            pass
        raise JevError("The Jev provider did not return a declared choice.")
