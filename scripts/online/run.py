import argparse
import os
import re
from pathlib import Path

from online import drive, submit
from rock_host import host


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--drive", metavar="RUN")
    mode.add_argument("--evaluate", metavar="RUN", help="replay a verified checkpoint on its original batch")
    mode.add_argument("--batch-size", type=int, choices=[4, 32])
    parser.add_argument("--cards", type=int, choices=[16, 32, 64], default=16)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--limit", type=int, default=3072)
    parser.add_argument("--revision", type=Path)
    args = parser.parse_args()
    for run in (args.drive, args.evaluate):
        if run and not re.fullmatch(r"\d{10}-[0-9a-f]{8}", run):
            parser.error("expected the run identifier printed by submit")
    if args.drive:
        with host() as endpoint:
            os.environ["TT_ROCK_DOCKER_HOST"] = endpoint
            drive(args.drive)
    else:
        submit(args)


if __name__ == "__main__":
    main()
