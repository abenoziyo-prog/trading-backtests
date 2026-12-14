"""Serve the live dealer map (data/schwab/gex/live/) over HTTP to your own devices, for a cloud server.

    python bots/map_server.py                  # port 8080, Tailscale and this machine only
    python bots/map_server.py --port 8080 --dir data/schwab/gex/live

Then open http://<server>:8080/live_map.html (on a Tailscale device: http://gex-map:8080/live_map.html).

Why not `python -m http.server`: the open page loads its data file four times a second (gex_map.POLL_MS), and the
data only changes about once a second. This server
  - answers 304 Not Modified (a few hundred bytes) when the file has not changed since the browser's copy (ETag), and
  - sends the file gzip-compressed when it has,
so watching the map all day costs a fraction of the traffic of sending the whole file every time.

Who may connect: only addresses in ALLOW (this machine and Tailscale's private ranges); everyone else gets 403.
Nothing here talks to Schwab and nothing is written: it only reads files in --dir.
"""
from __future__ import annotations

import argparse
import gzip
import ipaddress
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "data" / "schwab" / "gex" / "live"
# this machine, and Tailscale's address ranges (IPv4 100.64.0.0/10, IPv6 fd7a:115c:a1e0::/48)
ALLOW = [ipaddress.ip_network(n) for n in ("127.0.0.0/8", "::1/128", "100.64.0.0/10", "fd7a:115c:a1e0::/48")]
GZIP_MIN = 1024          # bytes; smaller files are sent as they are
TYPES = {".js": "application/javascript; charset=utf-8", ".html": "text/html; charset=utf-8",
         ".csv": "text/csv; charset=utf-8", ".json": "application/json"}


def allowed(host: str, allow=ALLOW) -> bool:
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return any(ip in n for n in allow if n.version == ip.version)


def etag(st: os.stat_result) -> str:
    return f'"{st.st_mtime_ns:x}-{st.st_size:x}"'


class _Cache:
    """The gzip of the last version of each file, so a file read by several polls is compressed once."""

    def __init__(self) -> None:
        self.items: dict[Path, tuple[str, bytes]] = {}

    def gz(self, path: Path, tag: str, raw: bytes) -> bytes:
        hit = self.items.get(path)
        if hit and hit[0] == tag:
            return hit[1]
        out = gzip.compress(raw, compresslevel=6)
        self.items[path] = (tag, out)
        return out


def make_handler(root: Path, allow=ALLOW):
    root = root.resolve()
    cache = _Cache()

    class Handler(BaseHTTPRequestHandler):
        server_version = "gex-map"

        def log_message(self, fmt, *args):   # quiet: one line per request four times a second is noise
            pass

        def _fail(self, code: int) -> None:
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_HEAD(self):
            self.do_GET(body=False)

        def do_GET(self, body: bool = True):
            if not allowed(self.client_address[0], allow):
                return self._fail(403)
            rel = unquote(urlsplit(self.path).path).lstrip("/") or "live_map.html"
            path = (root / rel).resolve()
            if root not in path.parents and path != root or not path.is_file():
                return self._fail(404)
            try:
                st = path.stat()
                raw = path.read_bytes()
            except OSError:
                return self._fail(404)
            tag = etag(st)
            if self.headers.get("If-None-Match") == tag:
                self.send_response(304)
                self.send_header("ETag", tag)
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                return
            data, enc = raw, None
            if len(raw) >= GZIP_MIN and "gzip" in (self.headers.get("Accept-Encoding") or ""):
                data, enc = cache.gz(path, tag, raw), "gzip"
            self.send_response(200)
            self.send_header("Content-Type", TYPES.get(path.suffix, mimetypes.guess_type(path.name)[0] or "application/octet-stream"))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", tag)
            self.send_header("Cache-Control", "no-cache")   # the browser keeps a copy but asks each time whether it changed
            self.send_header("Vary", "Accept-Encoding")
            if enc:
                self.send_header("Content-Encoding", enc)
            self.end_headers()
            if body:
                self.wfile.write(data)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--bind", default="0.0.0.0", help="address to listen on (default all; ALLOW still applies)")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="folder to serve (default data/schwab/gex/live)")
    a = ap.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer((a.bind, a.port), make_handler(a.dir))
    print(f"serving {a.dir} on port {a.port} to this machine and Tailscale devices only", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
