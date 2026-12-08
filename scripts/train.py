"""PPO training against scripted bots that use Smogon sample teams.

One update = play a fixed number of whole battles against each bot in the mix
with the current network, then run the PPO update on every decision from them.
Needs the local server running.

    # step 5: random bot only
    .venv/bin/python scripts/train.py --out runs/ppo1
    # step 6: mix, continuing from the step 5 checkpoint
    .venv/bin/python scripts/train.py --out runs/ppo2 --init runs/ppo1/final.pt \
        --mix random:4,maxpower:8,heuristics:28 --entropy-coef 0.02 --updates 300 --eval-every 25
"""

import argparse
import asyncio
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ghostbot.evaluate import BOTS, FORMAT, account, evaluate, load_checkpoint, save_checkpoint
from ghostbot.features import DEFAULT_TEAM, load_default_encoder
from ghostbot.network import PolicyValueNet
from ghostbot.ppo import PPOConfig, build_batch, ppo_update
from ghostbot.rollout import GhostPlayer, SampleTeams


class ErrorCounter(logging.Handler):
    """Counts Showdown rejections (poke-env logs them at level 25)."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def emit(self, record):
        msg = record.getMessage()
        if "Error message received" in msg or "bigerror" in msg:
            self.count += 1


def parse_mix(text):
    """'random:4,heuristics:28' -> {'random': 4, 'heuristics': 28} battles per update."""
    mix = {}
    for part in text.split(","):
        bot, n = part.split(":")
        assert bot in BOTS, f"unknown bot {bot!r}; choose from {list(BOTS)}"
        mix[bot] = int(n)
    return mix


async def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mix = parse_mix(args.mix)
    per_update = sum(mix.values())
    cfg = PPOConfig(entropy_coef=args.entropy_coef)
    encoder = load_default_encoder()
    net = load_checkpoint(Path(args.init)) if args.init else PolicyValueNet(encoder.sizes).eval()
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    print(f"mix per update: {mix}   entropy coef: {cfg.entropy_coef}   init: {args.init or 'fresh'}", flush=True)

    learner = GhostPlayer(
        net, encoder, record=True,
        account_configuration=account("Ghost"), battle_format=FORMAT,
        team=DEFAULT_TEAM.read_text(), max_concurrent_battles=args.concurrent, log_level=25,
    )
    errors = ErrorCounter()
    learner.logger.addHandler(errors)
    opponents = {
        bot: BOTS[bot](
            account_configuration=account(bot), battle_format=FORMAT,
            team=SampleTeams(), max_concurrent_battles=args.concurrent,
        )
        for bot in mix
    }

    columns = (
        ["update", "battles", "steps", "train_win"] + [f"train_win_{b}" for b in mix]
        + ["mean_turns", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
           "explained_variance"] + [f"eval_{b}" for b in BOTS] + ["seconds"]
    )
    log = (out / "log.csv").open("w", newline="")
    writer = csv.DictWriter(log, fieldnames=columns)
    writer.writeheader()

    async def run_eval(update):
        result = {}
        for bot in BOTS:
            result[f"eval_{bot}"] = round(await evaluate(net, encoder, bot, args.eval_games), 4)
        save_checkpoint(out / f"update_{update:04d}.pt", net, update)
        shown = "  ".join(f"{b} {result[f'eval_{b}']:.0%}" for b in BOTS)
        print(f"  eval @ {update} ({args.eval_games} games each, greedy): {shown}", flush=True)
        return result

    start = time.time()
    row = await run_eval(0)
    writer.writerow({"update": 0, **row, "seconds": round(time.time() - start)})

    for update in range(1, args.updates + 1):
        wins = {}
        for bot, n in mix.items():
            await learner.battle_against(opponents[bot], n_battles=n)
            wins[bot] = learner.n_won_battles
            learner.reset_battles()
            opponents[bot].reset_battles()
        trajectories = learner.take_finished()
        assert len(trajectories) == per_update, f"{len(trajectories)} battles recorded"

        stats = ppo_update(net, optimizer, build_batch(trajectories, cfg), cfg)
        row = {k: round(v, 5) if isinstance(v, float) else v for k, v in stats.items()}
        row.update(
            update=update, battles=update * per_update,
            train_win=round(sum(wins.values()) / per_update, 3),
            mean_turns=round(stats["steps"] / per_update, 1), seconds=round(time.time() - start),
        )
        for bot, n in mix.items():
            row[f"train_win_{bot}"] = round(wins[bot] / n, 3)
        per_bot = " ".join(f"{b[:4]} {row[f'train_win_{b}']:.2f}" for b in mix)
        print(
            f"update {update:3d}  win {row['train_win']:.2f} ({per_bot})  steps {row['steps']:5d}  "
            f"entropy {row['entropy']:.3f}  ev {row['explained_variance']:+.2f}  "
            f"kl {row['approx_kl']:.4f}  clip {row['clip_frac']:.2f}  {row['seconds']}s",
            flush=True,
        )
        if update % args.eval_every == 0 or update == args.updates:
            row.update(await run_eval(update))
        writer.writerow(row)
        log.flush()

    save_checkpoint(out / "final.pt", net, args.updates)
    print(f"\nShowdown rejections: {errors.count}   empty masks: {learner.empty_masks}")
    print(f"checkpoints and log in {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--mix", default="random:40", help="battles per update for each bot, e.g. random:4,heuristics:28")
    ap.add_argument("--init", default=None, help="checkpoint to continue from")
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--concurrent", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-games", type=int, default=100)
    ap.add_argument("--out", default="runs/ppo1")
    ap.add_argument("--seed", type=int, default=0)
    asyncio.run(main(ap.parse_args()))
