"""bots/map_server.py: who may connect, 304 when unchanged, gzip, no escape from the served folder."""
import gzip
import http.client
import ipaddress
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bots"))
import map_server as ms  # noqa: E402


def test_allowed_addresses():
    assert ms.allowed("127.0.0.1") and ms.allowed("100.101.102.103") and ms.allowed("fd7a:115c:a1e0::1")
    assert ms.allowed("::ffff:100.64.0.5")
    assert not ms.allowed("8.8.8.8") and not ms.allowed("10.128.0.2") and not ms.allowed("2001:db8::1")
    assert not ms.allowed("not an ip")


@pytest.fixture
def server(tmp_path):
    (tmp_path / "es_map.data.js").write_text("__gex(" + '{"x":1}' * 500 + ");")
    (tmp_path / "live_map.html").write_text("<html>map</html>")
    (tmp_path.parent / "secret.txt").write_text("no")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ms.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], tmp_path
    srv.shutdown()


def get(port, path, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", path, headers=headers or {})
    r = c.getresponse()
    return r, r.read()


def test_gzip_then_304_then_200_after_change(server):
    port, d = server
    r, body = get(port, "/es_map.data.js", {"Accept-Encoding": "gzip"})
    assert r.status == 200 and r.getheader("Content-Encoding") == "gzip"
    assert gzip.decompress(body) == (d / "es_map.data.js").read_bytes()
    assert len(body) < len(gzip.decompress(body)) / 5
    tag = r.getheader("ETag")
    r, body = get(port, "/es_map.data.js?t=1", {"If-None-Match": tag})
    assert r.status == 304 and body == b""
    (d / "es_map.data.js").write_text("__gex({});")
    r, body = get(port, "/es_map.data.js", {"If-None-Match": tag})
    assert r.status == 200 and body == b"__gex({});"


def test_default_page_and_no_escape(server):
    port, _ = server
    r, body = get(port, "/")
    assert r.status == 200 and body == b"<html>map</html>"
    assert get(port, "/../secret.txt")[0].status == 404
    assert get(port, "/%2e%2e/secret.txt")[0].status == 404
    assert get(port, "/missing.js")[0].status == 404


def test_outsiders_refused(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ms.make_handler(tmp_path, allow=[ipaddress.ip_network("100.64.0.0/10")]))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert get(srv.server_address[1], "/")[0].status == 403
    finally:
        srv.shutdown()
