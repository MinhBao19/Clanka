import io
import json
from threading import Thread
from types import SimpleNamespace
from urllib.request import Request, urlopen

import pytest

from reasoning import __main__ as cli
from reasoning import openai
from reasoning.offline import offline_choose


OPTIONS = {"on": "Place on an object", "unsupported": "Unsupported request"}


def response_with(part):
    return json.dumps({"status": "completed", "output": [
        {"type": "reasoning", "summary": []},
        {"type": "message", "role": "assistant", "content": [part]},
    ]}).encode()


def choice_response(choice):
    return io.BytesIO(response_with({"type": "output_text", "text": json.dumps({"choice": choice})}))


def test_openai_requests_a_strict_responses_choice(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    chooser = openai.OpenAIChooser(timeout=4)
    context = {"command": "Move the glass to the coaster."}

    def open_request(request, *, timeout):
        assert request.full_url == "https://api.openai.com/v1/responses"
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == "Bearer test-key"
        assert timeout == 4
        body = json.loads(request.data)
        assert body["model"] == "test-model" and body["store"] is False
        assert json.loads(body["input"]) == {"context": context, "question": "Which action?", "options": OPTIONS}
        output = body["text"]["format"]
        assert output["type"] == "json_schema" and output["strict"] is True
        assert output["schema"]["properties"]["choice"]["enum"] == list(OPTIONS)
        return choice_response("on")

    monkeypatch.setattr(chooser._opener, "open", open_request)
    assert chooser(context, "Which action?", OPTIONS) == "on"


@pytest.mark.parametrize("body, message", [
    (b'{"status":"incomplete"}', "did not complete"),
    (response_with({"type": "refusal", "refusal": "Model text"}), "refused"),
    (response_with({"type": "output_text", "text": '{"choice":"invented"}'}), "declared choice"),
    (response_with({"type": "output_text", "text": "invalid response JSON"}), "declared choice"),
])
def test_openai_rejects_unusable_decisions(monkeypatch, body, message):
    chooser = openai.OpenAIChooser("test-key")
    monkeypatch.setattr(chooser._opener, "open", lambda *args, **kwargs: io.BytesIO(body))
    with pytest.raises(openai.OpenAIError, match=message):
        chooser({}, "Which action?", OPTIONS)


def test_openai_cli_and_demo_use_the_same_planner(monkeypatch, capsys, tmp_path):
    fixture = (cli.HERE / "demo_scene.json").read_bytes()
    monkeypatch.setattr(cli, "HERE", tmp_path / "reasoning")
    cli.HERE.mkdir()
    demo = cli.HERE / "demo_scene.json"
    demo.write_bytes(fixture)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=test-key\n")

    def open_request(request, **kwargs):
        assert request.get_header("Authorization") == "Bearer test-key"
        body = json.loads(request.data)
        assert body["model"] == "gpt-5.4-mini"
        decision = json.loads(body["input"])
        return choice_response(offline_choose(**decision))

    monkeypatch.setattr(openai, "build_opener", lambda *handlers: SimpleNamespace(open=open_request))
    command = "Move the glass slightly left, then reach toward the bottle and can, then tilt left, then wave the glass."
    assert cli.main(["plan", "--scene", str(demo), "--command", command, "--mode", "openai"]) == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["mode"] == "openai" and planned["status"] == "success"
    assert [step["action"] for step in planned["actions"]] == [
        "move_relative", "reach", "reach", "tilt_left", "pick_up", "wave_object", "move_to", "release",
    ]
    assert planned["actions"][0]["offset_m"] == [0, 0.05, 0]

    with cli.ThreadingHTTPServer(("127.0.0.1", 0), cli.DemoHandler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(f"{base}/api/demo", timeout=3) as reply:
                config = json.load(reply)
            assert config["openai_available"] is True
            request = Request(f"{base}/api/plan", data=json.dumps({
                "scene": config["scene"], "command": command, "mode": "openai",
            }).encode(), headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=3) as reply:
                assert json.load(reply) == planned
        finally:
            server.shutdown()
            worker.join()
