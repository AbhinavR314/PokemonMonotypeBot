# Project Map

## Purpose
A reinforcement learning (RL) framework that trains an agent to play Pokemon Showdown battles in Gen 9 Monotype.

## Requirements
- Format: Gen 9 Monotype on Pokemon Showdown.
- Format rules (checked in Showdown's config/formats.ts on 2026-12-03): Standard, Evasion Abilities Clause, Same Type Clause, Terastal Clause. Terastallization is banned, so it is not an action, and the team's Tera types have no effect.
- The agent always plays one fixed team, supplied by the user. It is a Ghost team: Flutter Mane (Choice Specs), Gholdengo (Colbur Berry), Sinistcha (Leftovers), Dragapult (Choice Scarf), Spectrier (Leftovers) and Zoroark-Hisui (Life Orb). The full export (sets, EVs, natures, Tera types) was given in chat on 2026-12-03 and should be saved as a team file once the project structure is chosen.

## Components
None implemented yet. The folder holds only these notes.

Chosen design (confirmed 2026-12-03, not implemented):
- RL framing (learner): episode = one battle; step = one turn. Actions = the active Pokemon's moves or switches (no Tera, which is banned).
- Observation (learner): own team fully known; field state (active Pokemon, boosts, weather, status, etc.); unrevealed opponent info estimated from Smogon usage stats as priors, updated when revealed.
- Action handling (learner, 2026-12-03; output count revised to 10 in step 4): 4 moves + 6 fixed per-teammate switches; illegal actions are masked to −∞ before the softmax using the legal options from Showdown's request. The mask is stored with each step so it can be reapplied during training updates (necessary detail, explained by the AI).
- Opponents (learner, confirmed 2026-12-03): sample teams from each Monotype type; phase 1 against a random bot; phase 2 self-play against a mix of past checkpoints. Evaluation is win rate against fixed bots.
- Opponents/eval details (AI-proposed, approved): only Ghost-side turns are used for updates, with opponent checkpoints frozen; fixed bots = random legal + max damage; win rate reported per opponent type; about 400 evaluation games per checkpoint.
- Algorithm (learner, confirmed 2026-12-03): PPO, γ = 0.99 (battles of about 30 turns). AI-proposed and approved: GAE λ = 0.95; batches of whole battles. Network superseded by step 4: structured body, 10 outputs.
- PPO implementation (learner, 2026-12-03): written by hand in PyTorch, modeled on a single-file reference implementation (e.g. CleanRL) and adapted for masking and poke-env.
- Showdown connection (learner, 2026-12-03): poke-env (Python) against a locally run Showdown server (Node.js, smogon/pokemon-showdown). Not installed yet.
- Visible-state features (learner, confirmed 2026-12-03): everything for own Pokemon; species one-hot + types + base stats for all six opponents; move identity + derived facts, with not-applicable for status moves; field with layers and turns. AI-proposed and approved: fixed own slots, log2 multiplier + immune flag, turns elapsed, a separate species vocab.
- Observation details (AI-proposed, approved): per opponent Pokemon, a probability for each move/item/ability in the format vocabulary, with revealed = 1.0; unrevealed moves keep their usage marginals rescaled to the remaining slots (4 − revealed); a monthly Gen 9 Monotype chaos stats file saved locally rather than fetched live.

## Main Flow
Partial:
battle state from Showdown (poke-env, implemented) → [observation builder, implemented: 9,262 floats] → PolicyValueNet (implemented, untrained) → masked 10-way action → ActionMapper → Showdown order → … until win/loss
Connection to Showdown, the policy architecture and the training loop: unknown.

## Data and Trust Boundaries
Unknown.

## Build and Deployment
Implemented (step 1, verified 2026-12-03):
- showdown/ — shallow clone of smogon/pokemon-showdown, npm install done. Local config is config/config.js (copied from the example; `exports.repl = false` because the socket path is too long for macOS here).
- Start the server: `cd showdown && node pokemon-showdown start --no-security 8000`
- Validate a team: `node showdown/pokemon-showdown validate-team gen9monotype < teams/ghost.txt` (exit 0 = legal)
- .venv/ — Python 3.13 venv with poke-env 0.17.0 (no torch yet)
- teams/ghost.txt — the learner's Ghost team, verbatim
- scripts/random_vs_random.py — N battles of RandomPlayer vs. RandomPlayer in gen9monotype on localhost:8000, prints results and asserts the success checks

Implemented (step 2, verified 2026-12-03):
- data/stats/gen9monotype-0-2026-11.json — Smogon chaos snapshot, cutoff 0 (learner's choice), 444 species
- data/vocab.json — fixed slot order: 553 moves, 137 items, 231 abilities (≥1% on some species, plus <other>/<none>); 922 floats per Pokemon including the no-stats flag. Built by scripts/build_vocab.py, which refuses to overwrite without --force.
- src/ghostbot/priors.py — loader (load_species_priors, build_vocab), tracker (Revealed.from_pokemon, belief_for), encoder (Encoder.encode, encode_team → (6, 922))
- tests/test_priors.py — 16 pytest cases; run `.venv/bin/python -m pytest -q`
- scripts/debug_priors.py — RandomPlayer that prints beliefs about the opponent's active Pokemon each turn
- pyproject.toml — package metadata and the pytest path

Implemented (step 3, verified 2026-12-03):
- src/ghostbot/features.py — ObservationEncoder.encode(battle) → float32[9262]: own_team 60 | own_active 233 | own_moves 200 | opp_team 8400 (6 × [445 species + 18 types + 6 base stats + 9 visible + 922 priors]) | opp_active 233 | field 136. load_default_encoder() loads everything.
- data/species_vocab.json — 444 species + <other> (built by scripts/build_vocab.py, which now keeps existing files unless --force)
- tests/test_features.py — 14 tests
- scripts/sanity_features.py — encodes every turn of N live battles and checks size, finiteness and per-block ranges
- Note: priors.Encoder.encode_team (step 2) only sees Pokemon that have appeared; use ObservationEncoder.opponent_slots instead.

Implemented (step 4, verified 2026-12-03):
- torch 2.15.0 installed in .venv (CPU; MPS available)
- src/ghostbot/actions.py — ActionMapper: 10 actions (0-3 = active's moves in moveset order, with Struggle/recharge as 0; 4-9 = switch to Flutter Mane, Gholdengo, Sinistcha, Dragapult, Spectrier, Zoroark-Hisui). legal_mask(battle), to_action, to_order(player, battle, i). features._own_moves uses the same move_slots.
- src/ghostbot/network.py — PolicyValueNet: splits the obs into blocks; a shared opponent encoder 1400→128→64 over 6 slots; trunk 1246→256→256; policy head 10 logits; value head 1. masked_distribution, act(). 575,435 parameters. No memory.
- tests/test_network.py — 11 tests (41 total)
- scripts/sanity_network.py — masked-random and untrained-network players vs. RandomPlayer; counts Showdown rejections (the player log level must be 25 or the errors are filtered out)

## Unknowns
- Build order: not chosen
- Within-battle memory; Illusion: not chosen
- Damage-estimate feature (poke_env.calc): deferred
- Sourcing sample teams (which threads, how many per type): not chosen
- Reward shaping beyond ±1 win/loss: not chosen
- Compute available for training: unknown

## Added 2026-12-07
- Implemented: `scripts/fetch_sample_teams.py` downloads 31 Smogon sample teams into `teams/samples/` (with `manifest.json`); all validate for gen9monotype.
- Chosen design (not yet implemented): potential-based reward shaping from HP remaining and Pokemon standing, weighted below the ±1; experience collected through player callbacks; opponents use the sample teams.
- Unknowns resolved: sample team sourcing, reward shaping approach.
- Implemented 2026-12-08 (step 5): `src/ghostbot/ppo.py` (shaping, GAE, clipped update), `rollout.py` (GhostPlayer recording via callbacks, SampleTeams), `evaluate.py`, `scripts/train.py`, `scripts/evaluate.py`, `tests/test_ppo.py`. First trained checkpoint in `runs/ppo1/` (99% vs Random, 81% vs MaxBasePower over 400 games).
- Main Flow now: battles vs Random bot with sample teams → GhostPlayer records each decision → shaped rewards + GAE per battle → PPO update → repeat; evaluation against fixed bots.
- Not yet built: self-play against past checkpoints, per-type win rates.
- Implemented 2026-12-08 (step 6): `scripts/train.py` takes a bot mix, a starting checkpoint and an entropy coefficient; `runs/ppo2/` holds the mixed-bot run (98.8% Random, 95.2% MaxBasePower, 48.8% SimpleHeuristics over 400 games). Chosen design change: scripted-bot mix replaces self-play for now, because a checkpoint can only pilot the Ghost team.
- Added 2026-12-08: `scripts/fetch_candidate_teams.py` and `teams/candidates/` (101 validated community teams from the Smogon thread's later pages). Not wired into training or evaluation yet.
- Implemented 2026-12-08: `scripts/make_split.py` writes `teams/split.json` (96 training, 36 held-out teams). `SampleTeams(pool)` reads it; training uses the training pool; `scripts/evaluate.py` reports both pools.
- 2026-12-08: `runs/ppo3/` is the current best checkpoint (trained on the 96-team pool): about 58% vs SimpleHeuristics on training-pool teams, 56% on held-out teams.

