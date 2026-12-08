"""Download community-submitted Gen 9 Monotype teams and validate each one.

Source: pages 2-9 of Smogon's "SV Monotype Sample Teams" thread (submissions,
less vetted than the approved archive in teams/samples/). VERIFIED ids were
read word-for-word from the thread; UNVERIFIED ids came from a summary of the
rest of each page, so their link to the thread is less certain. Either way a
team is only kept if Showdown's validator accepts it, and its type is worked
out from its Pokemon, not from the post's label.

Teams already in teams/samples/ (same six species) and repeats are skipped.
Output: teams/candidates/<type>_<n>.txt and teams/candidates/manifest.json.

    .venv/bin/python scripts/fetch_candidate_teams.py
"""

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

from poke_env.data import GenData

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "teams" / "samples"
OUT = ROOT / "teams" / "candidates"
DEX = GenData.from_gen(9).pokedex

VERIFIED = """
a2a1ae9a1c818aa5 7dc06cf77a6e96e5 946535b5c5031332 36e623f0093b7ef9 0c630d4564f8a80a ec89b370fa2bb233
f161ca67b2b35b75 2ec40af8ba0b5213 243c888dfb5f5a38 af0049d89ea2075c c095e39b3ccf7c49 d5113aea38c1e889
3e441935df4d124a 05700e1bf77bbfb4 fbe7242a0ce965fc 727213f2b8c28501 f15c652bff99f139 5ba32fedb0795e22
5bd3ecc769f95ba6 45516e9af7e3a7ec 29121a17704d29ee a3c6009c3d7b124a e3899bfb9c11c39e f15feba16583bdce
a7596de81c9f05a4 02f01d3e1255cced 342cfb9817b8b1de 510b314298cd8518 f9edea7e3da13df7 9b19d961394398e9
ef675a7322d18546 772d33633aa8d194 7d1fae082aa3ad74 e78fd502fac2231d 23f226f9cb0a8f6c 657eb767cddade48
f155db0b03ed71a9 b76eb901696daf42 00f1ce7b5bd8ce8b 942b67fec33acf3d 296ba5a9036d1d79 85e0efac05c05295
3fb705c93119919c dbf8b22f5c465206 2e9be9fd7b6fa788 f5863519c5112fc2 bc0495d3dda5cbd7 323b646489041563
4b108c76b52a5627 5098f8d593dad939 0ca058100e6be461 e64d5cbf1f085398 3dd2a559839f32f2 01587afb41dcd7ed
3d0ba37ae3427cc9 ddf69a6e5a217d09 ab25e43ae85908a9 3841a723c4a4f034 6f983a4d099cecfe 9cfcb0dd16142ccb
38a599349467a0f2 d7754aaa1a83582c 48b6fac5abf3eac4 d76c90632deb3f12 dfe415313dbe0ac9 57e510e3bdaf5c06
f21d7aecfafbf30b 34eef7480aca0e56 582b05183e20d740 068863a5eb35a63c c8729de2d6fbe90f 2761ee719f37c66e
8ed6570d2745d45a bfc1b71c6488bb8b 1446a1b77de4f54e 389c3db578f3e565 3ee44a8fe2475086 f32b74e755963ea4
dd2592d86797a366 59d5b9ed5469f8ae 5bda7a21e08340ad 17f028388893d835 96cb87edd43e4de0 68d342195878ee4f
ebfca10f34cb7e4b 22501703c21eb7ac fe2f6e9cafe7f0b3 0eab64fb6b800fe3 b7906df4227e16bb 1d9befbae7cefb44
54486fad34e0fe21 0f9d6738de156f45 029710d9731b30bc 3ef3abc4717cc52c c5800cf7c9f8bfe9 da9899e481f09028
57966fb51ceee430 9672af8c4c615b87 23a00be258d971d8 607d7e0a5bfce92f c44948693a726e21 0ddcad190b8092a4
2e04b2a6999ec813 a31d290005b8b4eb ba9f950267d5f5f4 6046a21867364ddc 6a932851774ee288 520c39f5176ef0d0
9d5e80f26a1ca73c 0f4caf9e9b973dc8 f75a43510ca004a1 eda866548c131561
""".split()

# Only for the nine types that have a single approved sample team.
UNVERIFIED = """
4649a09f5d68f8de 0be4e15828c05862 0c005740863e0f80 4a51cf8d3a56dd09 6f8ea7a1728aeb6d 20d7ef5ae3cabadc
0565d6a847a49840 a098f621f70807a0 2cbfb2868b79231c 115144dac8efe2bc 27fbd21049f1208d f54ef650959069a7
78c3bfee53e168b4 80565f5a38438ff9 b1e08ce6edd9ceea 9244b5489e7873d7 5c2318e9f384b2f6 90c03bece0ff6fcf
26f5047fcbe2309f 9eb6b8d62b7e2a36 71b7d9181c82192d 0a1e26dd552229be 65db8aeabddd7f19 9b5e24b0ccbca0eb
fe796f467ffa1f44 a0ec59b10882a6c3 cf226329f7fabec9 c557f2b1897db7f8 bfc95724344c0b6b 386ed37b4adcce64
f29c033915284dbc fad2b35f3c54406b 42debb7ec40c2b7a f45eb5ef65187eb5 1e7886356284b801 74bf8902c51bca68
fa8ce49583e3391d 901d88a3860a0ffb 9fdd61855370364c 9b231ee729e59449 74188a2850f539fe 207df93d8514cd81
a56f2f4a033b17b3 44e3576c5e07346f 628a6f0e651dbe9e 409402a05f97ec73 9ab79e5247989f8d 6e6299dd2cd62a46
3f96d8c7f8f0bb44 db46a49f65aff0c0 41b07574eb8f9fea 1517bb3fe43be6c3 5e8481a40b762d09 d0ced82ba5567217
f4648c3124e7d8a8 6d243af0894282de 86fadd15fab6ae84 03b260cd8a6608de 06810d7029240cde 89d6dd2893139de2
5c1e14bd237da00a 71540f0c2cfb2a09 fc5d42980e0be9d7 8add241657534698 cc0af7da387d44a9 25b5554d481120ba
bf9a3b46f58957de 45a1e58c47b5301e 318385eb4a62ad31 1038843fde08b219 fadf7533e6c03be4 4320fc03d7d71657
af0e4ff44b448cc0 6015e721169fbe81 f2accbc34ff09a66
""".split()


def to_id(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def species_of(text):
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        sp = lines[0].split("@")[0].strip()
        sp = re.sub(r"\s*\((M|F)\)$", "", sp)
        if "(" in sp:
            sp = sp[sp.rindex("(") + 1 : sp.rindex(")")]
        out.append(to_id(sp))
    return out


def team_key(species):
    # Same six base species = same team for our purposes (ignores form spelling).
    return tuple(sorted(to_id(DEX[s].get("baseSpecies", s)) if s in DEX else s for s in species))


def shared_types(species):
    types = None
    for s in species:
        if s not in DEX:
            return []
        t = {x.lower() for x in DEX[s]["types"]}
        types = t if types is None else types & t
    return sorted(types or [])


def fetch(paste_id):
    req = urllib.request.Request(f"https://pokepast.es/{paste_id}/raw", headers={"User-Agent": "team-fetch-script"})
    with urllib.request.urlopen(req, timeout=30) as r:
        text = r.read().decode("utf-8").replace("\r\n", "\n")
    return "\n".join(l.rstrip() for l in text.strip().splitlines()) + "\n"


def validate(text):
    p = subprocess.run(["node", "pokemon-showdown", "validate-team", "gen9monotype"],
                       input=text, capture_output=True, text=True, cwd=ROOT / "showdown")
    return p.returncode == 0, (p.stderr or p.stdout).strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.txt"):
        old.unlink()
    seen = {team_key(species_of(f.read_text())): f"samples/{f.name}" for f in sorted(SAMPLES.glob("*.txt"))}
    counts, manifest, tally = defaultdict(int), [], defaultdict(int)
    ids = [(i, True) for i in dict.fromkeys(VERIFIED)]
    ids += [(i, False) for i in dict.fromkeys(UNVERIFIED) if i not in set(VERIFIED)]
    for n, (pid, verified) in enumerate(ids, 1):
        entry = {"url": f"https://pokepast.es/{pid}", "link_verified": verified}
        try:
            text = fetch(pid)
        except (urllib.error.URLError, TimeoutError) as e:
            entry["status"] = f"fetch failed: {e}"
        else:
            species = species_of(text)
            key = team_key(species)
            ok, problems = validate(text)
            types = shared_types(species)
            entry.update(species=species, types=types)
            if not ok:
                entry["status"] = "invalid: " + problems.replace("\n", " | ")[:300]
            elif len(species) != 6:
                entry["status"] = f"not six Pokemon ({len(species)})"
            elif key in seen:
                entry["status"] = f"duplicate of {seen[key]}"
            elif not types:
                entry["status"] = "could not work out the type"
            else:
                type_ = types[0] if len(types) == 1 else "+".join(types)
                counts[type_] += 1
                name = f"{type_.replace('+', '-')}_{counts[type_]}.txt"
                (OUT / name).write_text(text)
                seen[key] = f"candidates/{name}"
                entry.update(status="kept", file=name, type=type_)
        tally[entry["status"].split(":")[0].split(" of ")[0]] += 1
        manifest.append(entry)
        if n % 25 == 0:
            print(f"  {n}/{len(ids)} checked", flush=True)
        time.sleep(0.3)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("\noutcomes:", dict(tally))
    print("kept per type (confirmed link / uncertain link):")
    per = defaultdict(lambda: [0, 0])
    for e in manifest:
        if e["status"] == "kept":
            per[e["type"]][0 if e["link_verified"] else 1] += 1
    for t in sorted(per):
        print(f"  {t:16s} {per[t][0]:3d} / {per[t][1]:3d}")


if __name__ == "__main__":
    main()
