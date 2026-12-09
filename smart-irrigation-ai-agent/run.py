"""Main launcher for AquaMind Smart Irrigation AI Agent (Web UI or CLI benchmark)."""

import argparse

from app import create_app
from cli import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="AquaMind Smart Irrigation AI Agent")
    parser.add_argument("--cli", action="store_true", help="Run headless CLI benchmark instead of web server")
    parser.add_argument("--hours", type=int, default=72, help="CLI simulation hours (default: 72)")
    parser.add_argument("--weather", type=str, default=None, choices=["normal", "heatwave", "monsoon", "drought"])
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web server host")
    parser.add_argument("--port", type=int, default=5000, help="Web server port")
    args = parser.parse_args()

    if args.cli:
        run_benchmark(hours=args.hours, weather_event=args.weather)
    else:
        app = create_app()
        print(f"Starting AquaMind Smart Irrigation AI Dashboard at http://{args.host}:{args.port}")
        app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
