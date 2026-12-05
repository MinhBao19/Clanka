import os
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import urlopen

import pytest

from interface import __main__ as interface


@pytest.mark.parametrize("handler", [interface.ControllerHandler, interface.PanelHandler])
def test_asset_routes_prefer_fresh_builds(handler, tmp_path, monkeypatch):
    monkeypatch.setattr(interface, "HERE", tmp_path)
    build = tmp_path / "build"
    build.mkdir()

    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        server.controller = None
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()

        def fetch(path):
            with urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=3) as response:
                return response.headers["Content-Type"], response.read()

        try:
            for name, mime in [("app.js", "text/javascript"), ("style.css", "text/css")]:
                content_type = f"{mime}; charset=utf-8"
                source = tmp_path / name
                source.write_bytes(b"readable")
                os.utime(source, (200, 200))
                assert fetch(f"/{name}") == (content_type, b"readable")

                built = build / name
                built.write_bytes(b"minified")
                os.utime(built, (300, 300))
                assert fetch(f"/{name}") == (content_type, b"minified")

                os.utime(source, (400, 400))
                assert fetch(f"/{name}") == (content_type, b"readable")

            (tmp_path / "index.html").write_bytes(b"page")
            (build / "index.html").write_bytes(b"unused")
            assert fetch("/") == ("text/html; charset=utf-8", b"page")
        finally:
            server.shutdown()
            thread.join()
