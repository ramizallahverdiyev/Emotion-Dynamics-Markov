"""Tiny local server for the web demo (127.0.0.1 only).

Python's built-in ``http.server`` ignores HTTP ``Range`` requests, so browsers cannot
seek in the video. This handler supports them.
"""
from __future__ import annotations

import os
import re
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class RangeHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        path = self.translate_path(self.path)
        rng = self.headers.get("Range")
        if not rng or os.path.isdir(path) or not os.path.exists(path):
            return super().send_head()
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        size = os.path.getsize(path)
        start = int(m.group(1)) if m and m.group(1) else 0
        end = min(int(m.group(2)) if m and m.group(2) else size - 1, size - 1)
        if start > end:
            self.send_error(416)
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remaining = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        while remaining > 0:
            chunk = source.read(min(256 * 1024, remaining))
            if not chunk:
                break
            try:
                outputfile.write(chunk)
            except (ConnectionResetError, BrokenPipeError):
                break
            remaining -= len(chunk)
        self._remaining = None

    def log_message(self, *args):
        pass


def serve(directory, port: int = 8611, open_browser: bool = True) -> None:
    if not (directory / "data.js").exists():
        raise FileNotFoundError(f"{directory / 'data.js'} is missing: run "
                                "`emotion-dynamics web-export` first")
    srv = ThreadingHTTPServer(("127.0.0.1", port), partial(RangeHandler, directory=str(directory)))
    url = f"http://127.0.0.1:{port}/index.html"
    print("Web demo:", url, "(Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
