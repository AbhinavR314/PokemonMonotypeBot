"""Step 5: final evaluation of a checkpoint against the fixed bots.

    .venv/bin/python scripts/evaluate.py runs/ppo1/final.pt [--games 400] [--teams train|heldout|both] [--sampled]
"""

import argparse
import asyncio
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ghostbot.evaluate import BOTS, evaluate, load_checkpoint
from ghostbot.features import load_default_encoder
from ghostbot.network import PolicyValueNet


async def main(args):
    encoder = load_default_encoder()
    net = PolicyValueNet(encoder.sizes).eval() if args.checkpoint == "untrained" else load_checkpoint(Path(args.checkpoint))
    mode = "sampled" if args.sampled else "greedy"
    pools = ["train", "heldout"] if args.teams == "both" else [args.teams]
    for pool in pools:
        for bot in BOTS:
            wr = await evaluate(net, encoder, bot, args.games, greedy=not args.sampled, pool=pool)
            se = math.sqrt(wr * (1 - wr) / args.games)
            print(f"{pool:8s} teams vs {bot:10s}: {wr:.1%} +- {se:.1%} ({args.games} games, {mode})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="path to a .pt file, or 'untrained'")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--teams", choices=["train", "heldout", "both"], default="both")
    ap.add_argument("--sampled", action="store_true", help="sample actions instead of taking the top one")
    asyncio.run(main(ap.parse_args()))
