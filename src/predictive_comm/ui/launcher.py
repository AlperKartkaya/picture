"""Launch the local Streamlit workbench from the project console script."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    """Start Streamlit with the repository's workbench app."""
    from streamlit.web import cli as streamlit_cli

    app_path = Path(__file__).with_name("app.py")
    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        "--server.headless=false",
    ]
    raise SystemExit(streamlit_cli.main())
