# Learning Progress

## Where things were left (paused 2026-12-08 at the learner's request)
- Nothing is running. The local Showdown server was stopped; restart it before any battle, training or evaluation:
  `cd showdown && node pokemon-showdown start --no-security 8000`
- 2026-12-08: the project now lives in /Users/abhin/PKMNMonotypeBot (moved at the learner's request). The Python environment (.venv) and Showdown's packages were rebuilt there and verified: 54 tests pass, the team validates, 60 quick battles ran. Both are git-ignored, so a fresh clone needs them rebuilt (`python3.13 -m venv .venv && .venv/bin/pip install poke-env==0.17.0 numpy pytest torch`; `cd showdown && npm install`).
- No checkpoint is pending. The last question put to the learner, still unanswered: what to look at next — win rate per opponent type, tuning the training settings, or a deferred feature (memory, damage estimate, Illusion).
- Current best checkpoint: runs/ppo3/final.pt (about 58% vs SimpleHeuristics on training-pool teams, 56% on held-out; ~99% vs Random; 88% / 95% vs MaxBasePower).
- To continue training from it: `.venv/bin/python scripts/train.py --out runs/ppo4 --init runs/ppo3/final.pt --mix random:4,maxpower:8,heuristics:28 --entropy-coef 0.02 --updates 300 --eval-every 25`
- To evaluate a checkpoint: `.venv/bin/python scripts/evaluate.py runs/ppo3/final.pt`
- Tests: `.venv/bin/python -m pytest -q` (54 passing).

## Continued training on the larger pool (run 2026-12-08)
- The learner asked to continue training on the 96-team pool. Same settings as runs/ppo2 (4/8/28 mix, entropy 0.02, 300 updates), starting from runs/ppo2/final.pt; output in runs/ppo3. 0 rejections, 0 empty masks, 1,081 s.
- 400 greedy games each, before → after. Training pool: Random 99.5 → 98.8, MaxBasePower 89.2 → 88.2, Heuristics 51.0 → 58.4 (two 400-game runs: 57.0 and 59.8). Held-out: Random 99.5 → 98.5, MaxBasePower 94.5 → 95.5, Heuristics 54.8 → 56.0.
- Reading: a clear gain against Heuristics on the training pool (about 7 points, beyond the noise); the held-out change (+1.2) is within noise. The gap between pools is small (about 2 points), so little overfitting. Progress is slow: roughly 7 points per 12,000 battles. MaxBasePower on the training pool stays near 88–89% while held-out is about 95%; cause not investigated.
- Open: what limits progress (settings never tuned; no memory; no damage estimate; opponent ceiling); per-type win rates.

## Team split (implemented 2026-12-08)
- Learner decided: split the 101 candidate teams between training and held-out evaluation (choice made without stated reasoning). The details were AI-proposed and approved: about a third of each type's candidates held out with a fixed seed, one Flying sample moved to held-out, type still drawn evenly, both sets reported.
- Result: teams/split.json has 96 training teams and 36 held-out teams, 18 types in each, no overlap. 54/54 tests pass.
- runs/ppo2/final.pt, 400 greedy games each. Training pool: 99.5% Random, 89.2% MaxBasePower, 51.0% Heuristics. Held-out: 99.5%, 94.5%, 54.8%. (On the original 31 samples it scored 98.8 / 95.2 / 48.8.) This checkpoint trained only on the 31 samples, so held-out and 65 of the 96 training-pool teams are unseen for it.
- Reading: no sign of overfitting to the 31 samples; the unseen community teams are, if anything, slightly easier than the approved ones. Team variety is not what limits the bot against the heuristics bot.
- Open: whether to continue training (now on the 96-team pool); per-type win rates; the ~85 unchecked links for non-short types.

## Build step 6 — training against a mix of scripted bots (implemented 2026-12-08)
- How it got here: the learner first chose self-play against past checkpoints. The AI raised that a checkpoint can only pilot the Ghost team (mirror-only self-play). The learner questioned whether it was then worth doing; after three options were laid out, they chose the scripted-bot mix. Self-play and a team-agnostic network are deferred.
- Learner proposed shares 25/25/50 (no reason given), asked for more explanation, then asked the AI to suggest defaults and approved them. So the settings are AI suggestions, not learner reasoning: 10/20/70 as a fixed 4/8/28 split, continue from runs/ppo1/final.pt, entropy coefficient 0.02, 300 updates, target ≥50% vs Heuristics with Random ≥95% and MaxBasePower ≥80%.
- Before: runs/ppo1/final.pt scored 96.8% vs Random, 81.8% vs MaxBasePower, 30.0% vs SimpleHeuristics (400 greedy games each).
- Result (runs/ppo2, 12,000 battles, 1,198 s, 0 rejections, 0 empty masks), 400 greedy games each: 98.8% ± 0.6 vs Random, 95.2% ± 1.1 vs MaxBasePower, 48.8% ± 2.5 vs Heuristics. The Heuristics target of 50% was narrowly missed (within noise of it); the other two were met and nothing was forgotten.
- Observations to discuss: the 100-game check at update 300 read 61% but the 400-game figure is 48.8%, a live example of evaluation noise; entropy rose from 0.34 to about 0.5–0.6; explained variance was informative again (+0.4 to +0.6) now that outcomes vary; the heuristics win rate was still rising slowly at the end.
- Design still open: more training vs. changing something (entropy, shares, learning rate); self-play / team-agnostic network; memory; Illusion; a damage estimate; per-type win rates; a second team for 9 types.

## Build step 5 — PPO training (implemented 2026-12-08)
- Learner decided: potential-based shaping with Φ from HP remaining and Pokemon standing, weighted below the ±1 (reasoning: winning must stay the main signal); Smogon sample teams for opponents, about 2 per type; said they were unsure about the collection route and the success criterion and accepted the AI's suggestions (player callbacks; unit tests + 400-game win rate vs Random + diagnostics). They have not yet explained in their own words why potential-based shaping keeps the best policy unchanged.
- AI additions, approved: Φ = 0.25·HP diff/6 + 0.25·standing diff/6; type picked uniformly then team; the 31 archive teams as they are; 40 battles/update, 10 concurrent; CleanRL defaults; 100 updates; eval cadence; checkpoints + CSV. Added during implementation: a small src/ghostbot/evaluate.py module shared by both scripts.
- Result: 53/53 tests pass (12 new). Run runs/ppo1: 100 updates, 4,000 battles, 433 s, 0 Showdown rejections, 0 empty masks. Final 400-game greedy eval: 99.0% ± 0.5 vs Random, 81.2% ± 2.0 vs MaxBasePower (sampled: 98.2% / 80.2%). A fresh untrained network: 62.3% ± 2.4 vs Random, 32.8% ± 2.3 vs MaxBasePower.
- Observations to discuss: the untrained network already beats Random about 62–69% of the time (the Ghost team against random play), so the baseline is not 50%; ~95% vs Random was reached by update 10; mean decisions per battle fell from ~61 to ~21; entropy fell from 1.72 to about 0.2 (near-deterministic, a risk for later self-play); explained variance stayed noisy around zero once nearly every battle was won (returns then barely vary, so the measure says little); the "untrained" row uses a different random network from the one training started from.
- Design still open: next opponent (self-play / checkpoint pool), memory (the learner chose "later"), Illusion, a damage estimate. Possibly revisit: entropy coefficient; the vocabulary threshold; γ; a second team for the 9 single-team types.

## Sample teams (gathered 2026-12-07)
- The learner asked for sample teams from Smogon, about 2 per type, to be fetched now.
- Source: the "Approved Sample Archive" post of Smogon's SV Monotype Sample Teams thread (dated Jan 2024). 31 teams, all 18 types: 1 each for Bug, Electric, Fire, Ghost, Grass, Ground, Ice, Normal, Rock; 2 for Dark, Fairy, Fighting, Flying, Poison, Psychic; 3 for Dragon, Steel; 4 for Water.
- Result: 31/31 pass `validate-team gen9monotype`, all with 6 Pokemon. The validator was shown to fail on a mixed-type team ("Your team must share a type").
- Gap against the learner's request: 9 types have only one team.
- 2026-12-08: the learner asked whether more teams would fix a "class imbalance". The AI corrected the framing (types are drawn evenly; the issue is variety within a type and no held-out teams for evaluation). The learner pointed to crob.at/teams/gen9monotype. Checked all 32 teams listed there: all valid, but 30 are identical to saved teams, one is the same Normal team with a different Terapagos spelling, and one is a new Water team (Water already has four). Nothing added; the nine single-team types are still short.
- 2026-12-08, later: at the learner's request the AI searched pages 2–9 of the Smogon thread (community submissions). 187 pastes checked by `scripts/fetch_candidate_teams.py`: 101 kept in `teams/candidates/` (valid, six Pokemon, not a repeat), 54 rejected by the validator (mostly Pokemon banned since posting: Gouging Fire, Gliscor, Ursaluna-Bloodmoon, Chien-Pao, Kingambit), 32 repeats. Kept per type: bug 7, dark 7, dragon 5, electric 15, fairy 2, fighting 2, fire 3, ghost 6, grass 12, ground 8, ice 10, normal 5, poison 2, psychic 8, rock 2, steel 3, water 4, flying 0. Not yet used in training or evaluation. Asked the learner: train on them, hold them out for evaluation, or split.

## Build step 4 — policy network and action mapping (implemented 2026-12-03)
- Learner decided: a structured body with a shared opponent encoder, reasoning that training data shouldn't be wasted on slot position (sound reasoning about weight sharing). Memory deferred after asking for an explanation (no memory / frame stacking / recurrent explained by the AI).
- Learner described the outputs as "how good each action is". The AI corrected this: PPO outputs are logits (choice preferences), and the value head estimates the position. "How good is an action" is Q from DQN.
- Switch mapping: the learner first proposed numbering relative to the active Pokemon (9 outputs), then asked for the tradeoff against fixed per-teammate outputs. After the explanation (relative numbering splits learning across outputs — the same argument they used for the structured body), they chose fixed per teammate, giving 10 outputs.
- AI additions, approved: sizes (opponent encoder 1400→128→64, trunk 1246→256→256), a linear value head, Struggle/recharge mapped to action 0, a separate actions module, and torch.
- During implementation: the features now take their move slots from ActionMapper.move_slots, so feature slot i always describes action i.
- Verification lesson (AI's own bug): the first live run reported 0 rejections, but poke-env logs Showdown errors at level 25 and the default logger level of 30 dropped them. A deliberately illegal order proved the detector was blind. After fixing it, the illegal order was caught, and the real run again showed 0 rejections. This is worth teaching: always check that a check can actually fail.
- Result: 41/41 tests pass. Live: 20 masked-random and 20 untrained-network battles, 963 and 1,218 decisions, 0 rejections, 0 empty masks, all 10 actions used. 575,435 parameters.

## Build step 3 — own team, opponent visible state, moves, field (implemented 2026-12-03)
- The learner asked for more explanation twice. The AI explained what poke-env exposes and the encoding choices (one-hot vs. numeric, scaling, identity vs. derived, sparse sets).
- Learner decided: include everything for own Pokemon; a species one-hot (after asking whether it was feasible) for all six opponents, plus types and base stats; moves with both identity and derived facts; a not-applicable value for status-move multipliers (their "other" idea); field with layers and turns.
- Learner reasoning: saw that slot order matters for Zoroark (correct about Showdown's party order for Illusion, confused with the network's input order, clarified by the AI). Expected the bot to learn Good as Gold immunity from practice. The AI added that this requires the identity to be visible and the features not to mislead.
- AI additions, approved: fixed own slots in team-file order; log2 multiplier ÷ 2 plus an immune flag; turns elapsed rather than remaining; a separate species_vocab.json; boosts/effects for active Pokemon only; damage calc deferred.
- Bug found in step 2 code: poke-env's opponent_team only lists Pokemon that have appeared once the battle starts, so step 2's encode_team encoded just the lead on turn 1. The step 3 encoder builds the six slots from teampreview_opponent_team and swaps in the live objects.
- Result: 30/30 tests pass (14 new); 5 live battles, 263 turns encoded, no problems. Vector size 9,262. The field block was all zeros in live battles because the Ghost mirror sets no field conditions, so it is checked only by unit tests for now.

## Build step 2 — usage-stat priors (implemented 2026-12-03)
- The learner asked for more explanation before deciding. The AI explained cutoff weighting, the mismatch between priors and training opponents, vector size and an "other" bucket, the loader/tracker/encoder split, and poke-env's item/ability states.
- Learner decided: cutoff 0 (picked at the approval prompt; no reason given), vocabulary of entries ≥1% plus an "other" bucket, unit tests and a debug player.
- AI additions, approved: saved vocab, a "no item" slot, an all-zero prior plus flag for missing species, Illusion out of scope.
- AI correction: the proposed "cap at 1.0" never triggers. The rescale factor (E − k)/(E − Σ revealed priors) is always ≤ 1, so unrevealed moves can only go down. The test was rewritten to check that. Teaching point to raise: under marginals, revealing a move never raises the others, although real sets are correlated.
- Result: 16/16 tests pass; the debug battle ran 45 turns and the beliefs updated correctly on reveals (moves, Leftovers, Life Orb).
- Observation: at cutoff 0 the ≥1% vocabulary is larger (553/137/231 including special slots, 922 per Pokemon) than at 1630 (431/97/197), because species with very few teams push rare entries over 1%.

## Build step 1 — infrastructure smoke test (implemented 2026-12-03)
- The learner chose the step (set up Showdown + poke-env, random vs. random). The AI proposed the success check, the mirror team, --no-security and 20 battles; the learner approved.
- Result: the team passed `validate-team gen9monotype`; 20/20 battles finished; P1 won 9–11; turns min 37 / median 53.5 / max 146.
- Observation worth discussing: random battles run much longer than the ~30 turns the learner assumed when choosing γ. Revisit γ once the agent plays purposefully.
- Design still open (can be deferred): within-battle memory, Illusion, reward shaping, sourcing sample teams.

## PPO implementation route
- The AI explained three options. Learner chose to write their own PPO modeled on a reference implementation (e.g. CleanRL), as a balance between learning and bot strength. Recorded 2026-12-03.

## Showdown connection
- The AI explained three options. Learner chose poke-env with a local server because it already provides a lot (protocol, state tracking, baseline players). The reasoning is brief but tied to saving infrastructure work. Recorded 2026-12-03.

## Algorithm and credit assignment
- The learner asked for elaboration. The AI explained the discounted return and γ, MC vs. bootstrapping, the advantage/GAE, and compared the algorithm families. No recommendation was made.
- Learner reasoning: chose PPO and set γ = 0.99 from the ~30-turn battle length (a correct link between the discount and the horizon). Did not give a reason for PPO over A2C.
- Confirmed 2026-12-03 with AI-proposed details (see project-map.md).

## Opponents and evaluation
- Learner reasoning: proposed sample teams per type to avoid mirror-only training, a random bot then self-play curriculum, and a past-checkpoint pool (which addresses the cycling issue the AI raised). Evaluation is against fixed bots.
- Gap: did not address whether opponent-side turns should train the network. The AI explained the on-policy reason for using only Ghost-side turns.
- Confirmed 2026-12-03 with AI-proposed details (see project-map.md).

## Action handling
- The learner raised both options themselves (exclude vs. penalize) and asked which is better. The AI explained the tradeoffs.
- Learner decided: mask illegal actions. Their reasoning: legality is already given by Showdown, so there is no point in learning it. This is sound reasoning about not spending the learning signal on information that is already known.

## Observation design
- Learner decided: Smogon usage stats as priors for hidden opponent info, updated on reveal. Confirmed 2026-12-03 together with the AI-proposed encoding, update rule and stats snapshot (see project-map.md).
- Concepts introduced by the AI: marginal vs. joint usage stats; within-battle vs. cross-battle information sources.

## RL problem framing
- Learner reasoning: listed the observation contents, the action types (move or switch), a terminal win/loss reward and self-play as an opponent idea. Recognised on their own that reward shaping is an open question.
- Demonstrated: corrected the episode definition to one match per episode and one turn per step after the explanation. They have not yet explained how the terminal reward reaches earlier steps.
- Needs reinforcement: making the plan for hidden information concrete. Partial observability (they assumed the whole opponent team is visible).
- Introduced by the AI: episode vs. step and credit assignment; partial observability; variable legal actions per turn.
- Correction: the AI wrongly listed Tera as an action. The learner pointed out that Gen 9 Monotype bans Tera, which is confirmed by the Terastal Clause in Showdown's formats.ts. The action space is moves and switches only.

## Showdown battle interface
- Introduced (AI explained, 2026-12-03): local Showdown server; text protocol over websocket; the `|request|` message lists legal options; the client replies with `/choose`; both players choose at the same time each turn; hidden information; Python wrapper libraries exist (poke-env named as one example, not chosen).
