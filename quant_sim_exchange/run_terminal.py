"""One-click launcher for the Live Simulated Exchange & Distributed Backtest Terminal."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the local simulated exchange terminal.")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765).")
    args = parser.parse_args()
    print(f"Starting Simulated Stock Exchange & Backtest Terminal at http://127.0.0.1:{args.port} ...")
    uvicorn.run("src.terminal.app:app", host="127.0.0.1", port=args.port, log_level="info")
