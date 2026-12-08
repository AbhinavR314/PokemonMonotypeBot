"""Split the opponent teams into a training pool and a held-out set.

  - approved samples (teams/samples): all to training, except one Flying team
    moved to held-out because Flying has no candidate teams;
  - candidates (teams/candidates): about one third of each type held out (at
    least one), the rest to training.

The choice is random with a fixed seed and saved to teams/split.json, so it
never changes between runs.

    .venv/bin/python scripts/make_split.py
"""

import json
import random
from collections import defaultdict
from pathlib import Path

TEAMS = Path(__file__).resolve().parent.parent / "teams"
SEED = 0


def main():
    rng = random.Random(SEED)
    train, heldout = [], []
    samples = [e for e in json.loads((TEAMS / "samples" / "manifest.json").read_text()) if e["valid"]]
    by_type = defaultdict(list)
    for e in json.loads((TEAMS / "candidates" / "manifest.json").read_text()):
        if e["status"] == "kept":
            by_type[e["type"]].append(f"candidates/{e['file']}")

    for type_, files in sorted(by_type.items()):
        files = sorted(files)
        rng.shuffle(files)
        k = max(1, round(len(files) / 3))
        heldout += [{"type": type_, "file": f} for f in files[:k]]
        train += [{"type": type_, "file": f} for f in files[k:]]

    covered = {e["type"] for e in heldout}
    for e in samples:
        entry = {"type": e["type"], "file": f"samples/{e['file']}"}
        if e["type"] not in covered:  # a type with no candidates: hold out one sample
            heldout.append(entry)
            covered.add(e["type"])
        else:
            train.append(entry)

    key = lambda e: (e["type"], e["file"])
    split = {"seed": SEED, "train": sorted(train, key=key), "heldout": sorted(heldout, key=key)}
    (TEAMS / "split.json").write_text(json.dumps(split, indent=1) + "\n")
    for name in ("train", "heldout"):
        per = defaultdict(int)
        for e in split[name]:
            per[e["type"]] += 1
        print(f"{name}: {len(split[name])} teams, {len(per)} types  " + " ".join(f"{t}:{n}" for t, n in sorted(per.items())))


if __name__ == "__main__":
    main()
