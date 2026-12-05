import io
import json
from urllib.error import HTTPError, URLError

import pytest

from reasoning import __main__ as cli
from reasoning.jev import JevChooser, JevError


OPTIONS = {"pick_up": "Pick up the glass", "stop": "No action is valid"}


@pytest.mark.parametrize(("base_url", "endpoint"), [
    (None, "https://api.typesafe.ai/v1/systemone"),
    ("https://jevmodel.org/", "https://jevmodel.org/v1/systemone"),
])
def test_jev_sends_typed_choice_and_returns_declared_option(monkeypatch, base_url, endpoint):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-credential")
    monkeypatch.setenv("TYPESAFE_JEV_MODEL", "jev-test-model")
    if base_url is None:
        monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("TYPESAFE_BASE_URL", base_url)
    chooser = JevChooser(timeout=3)
    context = {"command": "move the glass", "held_object": None}

    def open_request(request, *, timeout):
        assert request.get_method() == "POST"
        assert request.full_url == endpoint
        assert request.get_header("Authorization") == "Bearer test-credential"
        assert timeout == 3
        assert json.loads(request.data) == {
            "state": context,
            "model": "jev-test-model",
            "questions": {"decision": {
                "type": "choice", "instructions": "What action?", "criteria": OPTIONS
            }},
        }
        return io.BytesIO(b'{"answers":{"decision":{"type":"choice","choice":"pick_up"}}}')

    monkeypatch.setattr(chooser._opener, "open", open_request)
    assert chooser(context, "What action?", OPTIONS) == "pick_up"


def test_cli_loads_provider_from_dotenv_and_respects_export(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "HERE", tmp_path / "reasoning")
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    monkeypatch.setenv("TYPESAFE_API_KEY", "exported-credential")
    (tmp_path / ".env").write_text(
        "TYPESAFE_API_KEY=file-credential\nTYPESAFE_BASE_URL='https://jevmodel.org'\n"
    )
    cli.load_provider_env()
    chooser = JevChooser()

    def open_request(request, **_kwargs):
        assert request.full_url == "https://jevmodel.org/v1/systemone"
        assert request.get_header("Authorization") == "Bearer exported-credential"
        return io.BytesIO(b'{"answers":{"decision":{"type":"choice","choice":"pick_up"}}}')

    monkeypatch.setattr(chooser._opener, "open", open_request)
    assert chooser({}, "What action?", OPTIONS) == "pick_up"


def test_jev_rejects_plaintext_provider(monkeypatch):
    monkeypatch.setenv("TYPESAFE_BASE_URL", "http://jevmodel.org")
    with pytest.raises(JevError, match="HTTPS base URL"):
        JevChooser("test-credential")


@pytest.mark.parametrize("body, message", [
    (b'not JSON', "invalid JSON"),
    (b'{"answers":{"decision":{"type":"choice","choice":"unknown"}}}', "declared choice"),
    (b'{"answers":{"decision":{"type":"score","choice":"pick_up"}}}', "declared choice"),
    (b'{"answers":{}}', "declared choice"),
])
def test_jev_rejects_bad_responses(monkeypatch, body, message):
    chooser = JevChooser("test-credential")
    monkeypatch.setattr(chooser._opener, "open", lambda *args, **kwargs: io.BytesIO(body))
    with pytest.raises(JevError, match=message):
        chooser({}, "What action?", OPTIONS)


@pytest.mark.parametrize("failure, message", [
    (TimeoutError(), "timed out"),
    (URLError(TimeoutError()), "timed out"),
    (URLError("secret-error-body"), "unreachable"),
    (HTTPError("", 401, "secret-error-body", {}, io.BytesIO()), "HTTP 401"),
])
def test_jev_reports_transport_failures_without_response_body(monkeypatch, failure, message):
    chooser = JevChooser("test-credential")

    def open_request(*args, **kwargs):
        raise failure

    monkeypatch.setattr(chooser._opener, "open", open_request)
    with pytest.raises(JevError, match=message) as exc:
        chooser({}, "What action?", OPTIONS)
    assert "secret-error-body" not in str(exc.value)
    assert "test-credential" not in str(exc.value)


def test_jev_requires_credentials_and_two_options(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(JevError, match="TYPESAFE_API_KEY"):
        JevChooser()
    with pytest.raises(JevError, match="between 2 and 255"):
        JevChooser("test-credential")({}, "What action?", {"pick_up": "Pick up"})
