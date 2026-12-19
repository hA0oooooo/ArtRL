import argparse
import asyncio
import os
import re
from pathlib import Path

from compare import Panel, run
from rock_host import host
from scripts import ROOT


def main():
    parser = argparse.ArgumentParser(description="Screen in order and compare on the first saturated seed")
    parser.add_argument(
        "--direct", action="store_true", help="Text-only author and isolated verifier protocol"
    )
    parser.add_argument(
        "--instruction-only",
        action="store_true",
        help="27B only: keep the parent tests and solution when simplifying",
    )
    parser.add_argument("--reuse", help="Reuse an earlier run’s seed screen and unmodified retest")
    parser.add_argument("worker", help="run id from launch.py --panel")
    parser.add_argument("ids", nargs="+", help="offline CalibForge package names")
    parser.add_argument("--rsi", type=Path, default=ROOT.parent / "Harbor-RSI")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{10}-[0-9a-f]{8}", args.worker):
        parser.error("expected the run identifier printed by launch.py --panel")
    panel = Panel(
        args.worker,
        ROOT / "output" / "shell_compare" / args.worker,
        direct=args.direct or args.instruction_only,
        instruction_only=args.instruction_only,
    )
    try:
        with host(args.rsi) as endpoint:
            os.environ["TT_ROCK_DOCKER_HOST"] = endpoint
            asyncio.run(run(panel, args.ids, args.reuse))
    finally:
        panel.close()


if __name__ == "__main__":
    main()
