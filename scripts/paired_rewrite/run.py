import argparse
import asyncio
import os
from pathlib import Path
import re

from experiment import Grader, Policy, run
from rock_host import host
from scripts import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--fixed", type=Path, metavar="REVISION", help="train on the original prompt")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{10}-[0-9a-f]{8}", args.run):
        parser.error("expected the run identifier printed by launch.py")
    policy = Policy(args.run, ROOT / "output" / "paired_rewrite" / args.run)
    if not policy.channel.get().get("ready"):
        parser.error("wait for READY on the new GPU worker before starting")
    try:
        policy.output.mkdir(mode=0o700, parents=True)
        with host() as endpoint:
            os.environ["TT_ROCK_DOCKER_HOST"] = endpoint
            asyncio.run(run(policy, Grader(), args.fixed))
    finally:
        policy.close()


if __name__ == "__main__":
    main()
