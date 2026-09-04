"""Serve the static experiment replay without a backend application."""

from __future__ import annotations

import os
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def demo_directory() -> Path:
    """Return the repository's static demo directory."""
    override = os.environ.get("PREDICTIVE_COMM_DEMO_DIR")
    directory = Path(override) if override else Path(__file__).parents[3] / "demo"
    if not (directory / "index.html").is_file():
        raise FileNotFoundError(f"interactive demo not found at {directory}")
    return directory


def main() -> None:
    """Serve the demo on localhost and open it in the default browser."""
    directory = demo_directory()
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 8765), handler)
    url = "http://127.0.0.1:8765"
    print(f"Interactive replay: {url}")
    print(f"Static files: {directory}")
    threading.Timer(0.35, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
