"""Build the fixed vocabularies from the saved stats snapshot. Run once.

- data/vocab.json          move/item/ability slots for the priors (step 2)
- data/species_vocab.json  species one-hot slots (step 3)

Rebuilding changes what each vector slot means, which breaks any network
trained on the old vocabulary, so existing files are kept unless --force.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ghostbot.features import DEFAULT_SPECIES_VOCAB, build_species_vocab
from ghostbot.priors import DEFAULT_STATS, DEFAULT_VOCAB, build_vocab, load_species_priors, save_vocab

force = "--force" in sys.argv
priors = load_species_priors(json.loads(DEFAULT_STATS.read_text()))
print(f"species in stats: {len(priors)}")

if DEFAULT_VOCAB.exists() and not force:
    print(f"kept existing {DEFAULT_VOCAB.name}")
else:
    vocab = build_vocab(priors, threshold=0.01)
    save_vocab(vocab, DEFAULT_VOCAB)
    print(f"wrote {DEFAULT_VOCAB.name}: moves {len(vocab.moves)}, items {len(vocab.items)}, abilities {len(vocab.abilities)}")

if DEFAULT_SPECIES_VOCAB.exists() and not force:
    print(f"kept existing {DEFAULT_SPECIES_VOCAB.name}")
else:
    species = build_species_vocab(priors)
    DEFAULT_SPECIES_VOCAB.write_text(json.dumps(species, indent=0))
    print(f"wrote {DEFAULT_SPECIES_VOCAB.name}: {len(species)} slots")
