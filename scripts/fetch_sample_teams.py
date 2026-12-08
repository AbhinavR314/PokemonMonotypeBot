"""Download Smogon's approved SV Monotype sample teams and validate each one.

Source: post #2 ("Approved Sample Archive") of
https://www.smogon.com/forums/threads/sv-monotype-sample-teams.3733750/

Each team is saved to teams/samples/<type>_<n>.txt and checked with Showdown's
own validator for gen9monotype. Results go to teams/samples/manifest.json.

    .venv/bin/python scripts/fetch_sample_teams.py
"""

import json
import subprocess
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "teams" / "samples"
FORMAT = "gen9monotype"

TEAMS = [
    ("bug", "Webs Offense ft Slither Wing", "af9c84830e20623e"),
    ("dark", "Choice Band Meowscarada Offense", "10c80379a3fd3b22"),
    ("dark", "Muk BO", "4820bb75683218ba"),
    ("dragon", "Garchomp Offense", "ecd015baae5954bd"),
    ("dragon", "Specs Hydreigon Offense", "ad5824b9da8fb128"),
    ("dragon", "Dragon Dance Roaring Moon Offense", "92f751a51c0f0035"),
    ("electric", "Screens Offense", "72d2fe583cf3157c"),
    ("fairy", "Double Water", "c89aa11874b9081d"),
    ("fairy", "Tinkaton Offense", "2b63ac2f71214ffc"),
    ("fighting", "Triple Swords Dance", "963a7811907aa668"),
    ("fighting", "Breloom Offense", "8bf731567a4cc7ec"),
    ("fire", "Sun Offense", "73b038220fc64283"),
    ("flying", "Balance", "6711f5f8f38580f2"),
    ("flying", "Hazard Stack", "00c86fbe7d98c61f"),
    ("ghost", "Brambleghast Offense", "e1d3abac401af4ef"),
    ("grass", "Bulky Offense", "ac102903bb5039d6"),
    ("ground", "Sand Ground Offense", "2512075dd9439699"),
    ("ice", "HO Ice", "71a5c7bd894aff05"),
    ("normal", "Bulky Offense", "12d88b6bafa242a4"),
    ("poison", "Balanced", "c7645747f70e59d2"),
    ("poison", "Bulky Offense", "9d9c77d401bc785d"),
    ("psychic", "Terrain Offense", "931ff526e3857f2a"),
    ("psychic", "Screens HO", "921dd55211bea50f"),
    ("rock", "Hyper Offense", "78d277cbca78b1ad"),
    ("steel", "HexWave Gholdengo", "23c5b1ae0f0e4a9c"),
    ("steel", "Double Pivot Bulky Offense", "17a4a3713996b8dd"),
    ("steel", "Corviknight Bulky Offense", "a38d0db0816f7994"),
    ("water", "Keldeo Bulky Offense", "62bdc5756ed5396d"),
    ("water", "Manaphy Bulky Offense", "6c44b816f24cf889"),
    ("water", "Rain Offense", "18d12526d2baf489"),
    ("water", "Stall", "4acd94b3c1230b6f"),
]


def fetch(paste_id: str) -> str:
    req = urllib.request.Request(
        f"https://pokepast.es/{paste_id}/raw", headers={"User-Agent": "team-fetch-script"}
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8").replace("\r\n", "\n").strip() + "\n"


def validate(text: str):
    p = subprocess.run(
        ["node", "pokemon-showdown", "validate-team", FORMAT],
        input=text, capture_output=True, text=True, cwd=ROOT / "showdown",
    )
    return p.returncode == 0, (p.stderr or p.stdout).strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(int)
    manifest = []
    for type_, label, pid in TEAMS:
        counts[type_] += 1
        name = f"{type_}_{counts[type_]}.txt"
        entry = {"type": type_, "label": label, "file": name, "url": f"https://pokepast.es/{pid}"}
        try:
            text = fetch(pid)
            (OUT / name).write_text(text)
            entry["valid"], entry["problems"] = validate(text)
            entry["n_pokemon"] = len([b for b in text.strip().split("\n\n") if b.strip()])
        except Exception as e:  # network failure etc.
            entry["valid"], entry["problems"] = False, f"fetch failed: {e}"
        manifest.append(entry)
        print(("OK  " if entry["valid"] else "BAD ") + name, "-", label)
        if not entry["valid"]:
            print("     ", entry["problems"].replace("\n", "\n      "))
        time.sleep(0.5)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    ok = sum(e["valid"] for e in manifest)
    print(f"\n{ok}/{len(manifest)} valid")


if __name__ == "__main__":
    main()
