# CLAUDE.md — working rules for the TIL Bomberman AE agent

This file is the persistent reference. Re-read it after any context clear.

## Environment (HARD rules)
- **`python3.12` is the ONLY interpreter with deps** (gymnasium, til_environment).
  `python`/`python3` are 3.13 and will fail. There is no venv/uv/conda.
- macOS/zsh here has **no `timeout` command** — never wrap commands in it.
- `test_ae_local.py --seed N` is **NOT deterministic**: two identical runs differ
  ~7% (e.g. 10082 vs 10795). Never trust a single A/B; average many rounds and
  treat sub-~7% score differences as noise. The instrumentation metrics
  (below) are far more reliable signals than raw score.

## File roles
- `ae_manager.py` — the agent we edit. **All changes go here.** ("new" bot.)
- `ae_manager_old.py` + `scripts/belief_state_old.py` — frozen baseline. **Never edit.**
- `scripts/belief_state.py` — Belief State Manager (BSM), shared by new bot.
  Edit only if a fix truly belongs in belief state; prefer ae_manager.py.
- `scripts/analyze_decisions.py` — offline analyzer (inefficiency report + dataset).
- `scripts/capture_dataset.sh` — multi-config capture driver.

## Game mechanics (relied on by fixes)
- Actions: `0 FORWARD, 1 BACKWARD, 2 TURN_LEFT, 3 TURN_RIGHT, 4 STAY, 5 PLACE_BOMB`.
- Movement: FORWARD moves in facing dir; BACKWARD moves opposite (no turn).
  → **At most ONE turn is ever needed before moving** (turn once for
  perpendicular, BACKWARD for opposite). So any cell where the agent sits 2+
  steps with movement intent is wasted turning.
- Blast: Chebyshev radius 2 (`_BLAST_RADIUS=2`) with supercover-line LOS.
  LOS is symmetric → `_blast_cells_from(home)` = cells from which an enemy bomb
  hits `home`. Bomb timer `_BOMB_TIMER=4`; observed timer T explodes in T+1 steps.
- **No friendly fire**: our bombs never damage our own base/agent. Do NOT add
  own-base/own-agent blast guards.
- Agent–agent collision exists (can't enter an enemy-occupied cell); agents
  pass through bombs/bases.

## Pipeline (ae() phases, in order; dodge wraps the bomb/move phases)
P0 target-base · P1 state update · P3A bomb base · P3B bomb enemy ·
P3C anti-blocker bomb · P4 movement target (`_pick_movement_target` →
`_stabilize_target`) · P5 wall bomb · P6 move (`_move_toward` + dodge override).
Safety (`_dodge_override`) runs inside the bomb/move phases, so movement-target
choices can never compromise survival.

## Instrumentation workflow (observe-only; OFF by default)
- Capture: `AE_INSTRUMENT=1 [AE_INSTRUMENT_PATH=logs/decisions.jsonl] python3.12 \
  test_ae_local.py --our new --enemies old --seed 0`
  Logs one JSONL record per decision via the `_finalize` chokepoint
  (~26 features + inferred macro `option` + action). Never changes a decision.
- Multi-config: `scripts/capture_dataset.sh` (knobs: ROUNDS, SEEDS, ENEMIES, NOVICE).
- Analyze: `python3.12 -m scripts.analyze_decisions --log logs/decisions.jsonl \
  --csv logs/decisions_dataset.csv`
- One AEManager instance is reused across episodes (step resets to 0); the
  analyzer segments episodes by step-reset before joining outcomes. Capture only
  vs `--enemies old`/`random` so records are cleanly attributable to our agent
  (the "new" enemy bot would also log).

## Strategy decision (settled)
Keep the heuristic's main logic — **path to nearest enemy base / farm points en
route / bomb others / escape bombs / defend our base once all enemy bases are
destroyed**. PPO/BC is deferred: the measured bleeding is in the worker
(movement) and safety (dodge) layers, which PPO either can't or shouldn't own.
Improve the heuristic first; instrumentation is the scorecard.

## Verify-after-each-fix loop (REQUIRED)
1. `python3.12 -m py_compile ae_manager.py`
2. Re-capture: `rm -f logs/decisions.jsonl && AE_INSTRUMENT=1 python3.12 \
   test_ae_local.py --our new --enemies old --seed 0`
3. `python3.12 -m scripts.analyze_decisions --log logs/decisions.jsonl`
4. Confirm the targeted metric improved and others didn't regress.

## The three issues being fixed (instrumentation-measured)
1. **Movement steps that don't relocate (~40%)** — worker layer. Causes found:
   (a) movement-target dithering between equidistant static tiles — FIXED via
   `_stabilize_target` (target commitment/hysteresis). (b) path first-step
   flipping between equal-length routes → 2-turn waste — fix with
   turn-minimizing, blast-aware step selection in `_move_toward`.
   Clean metric = "excess stationary steps" (2+ steps at one cell w/ move intent).
2. **Standing in enemy blast (~20%)** — prefer non-danger cells among
   shortest-path steps so we don't loiter/route through blast.
3. **Walking into blast (~5%)** — never voluntarily step into a danger cell when
   a safe shortest-path step exists; `_dodge_override` still handles must-flee.

## Progress log
- DONE: collision-bomb fix, dodge safety-margin (`>=`), defend-home mode,
  instrumentation + analyzer + capture driver, `_stabilize_target` (issue 1a).
- Baseline metrics after `_stabilize_target` (seed 0, vs old, 50 rounds, 10k recs):
  non-relocating 39%; excess-stationary 10.8% of moves (turn-waste 39% / bomb 56%);
  standing-in-blast ~20%; long stationary runs 190 (was 387).
- DONE issue 1b: turn-minimizing `_best_step`/`_action_for_dirs` in `_move_toward`.
  Result (seed 0 vs old): non-relocating 39%→35%; excess turn-waste 338→292
  (~3.6% of moves; rest of "non-relocating" is structural grid-bend turning).
  Score 10082 (within noise). Remaining excess dominated by bomb-dumps (509,
  capped by `_BOMBS_TO_KILL_BASE` — by design, not a movement bug).
- DONE issue 2: blast-aware routing (`_blast_aware_dist`, `_BLAST_DETOUR_PENALTY=2`)
  in `_best_step` — detour around enemy blast when cheap. Result (seed 0):
  standing-in-blast 19.3%→18.0%; damage 281→276; hp -5780→-5660; score stable
  (~10300). Modest: ~53% of in-blast is combat (P3C/P6), not routable. Small
  turn-waste cost from detours. KEY: in-blast steps take damage 11.4% vs 1.4%
  when safe (8x), so blast exposure is a real cost.
- issue 3 FINDING: walk-into-blast is 88% UNAVOIDABLE (enemy bombs AFTER we
  move; no bomb on field at decision time in 88% of cases), only 4% cause
  damage. Mostly a measurement artifact; dodge layer works. Targeted fix: a
  1-step VOLUNTARY-entry safety margin in `_dodge_override` (only when stepping
  from safe into new blast). Result (seed 0): damage 276→252, hp -5660→-5160.

## FINAL RESULTS (all three fixes, validated)
Robust multi-seed instrumentation (3 seeds×20 rounds, 12k records):
  non-relocating 40%→35%; standing-in-blast ~20%→17.5%; excess turn-waste 3.4%.
Score A/B (NEW=all fixes vs OLD=baseline, 3 paired seeds, vs old enemies):
  NEW 185.7/196.8/198.4  vs  OLD 177.7/176.6/192.1  → NEW wins 3/3, +6.3% total.
  (Winning every paired seed beats the ~7% single-run noise.)
Fixes shipped in ae_manager.py:
  1. `_stabilize_target` (target commitment) + `_best_step`/`_action_for_dirs`
     (turn-minimizing step) — movement non-relocating.
  2. `_blast_aware_dist` + `_BLAST_DETOUR_PENALTY` in `_best_step` — blast-averse
     routing (standing-in-blast).
  3. voluntary-entry margin in `_dodge_override` — walk-into-blast (avoidable subset).
Notes / future levers (not done): bomb-dump excess (~5% of moves, capped by
  `_BOMBS_TO_KILL_BASE`, likely by design); in-blast during combat (P3C/P6,
  ~53% of in-blast) is not routable — would need engagement-timing logic.

## Later changes
- Heatmap (`enemy_prob`) removed from the NEW bot's logic only (user: redundant).
  Deleted the wall-bomb danger gate + `_WALL_DANGER_PROB` from ae_manager.py. NOTE:
  `enemy_prob` is still computed in the SHARED scripts/belief_state.py because
  ae_manager_old.py also imports it and uses it (line ~884); a full removal would
  need to first redirect old → belief_state_old.py. The new bot's only live
  heatmap use was that gate; frontier-danger terms were already dead (new bot
  calls `center_biased_frontier` with default danger_alpha=0).
- Near-base wall breakthrough: `_maybe_bomb_wall_to_base` (Phase 5, priority over
  general wall-bomb, allowed in burst_mode). Blasts a known destructible within
  `_WALL_TO_BASE_NEAR=2` of the target base that opens toward it, when the
  walls-respecting A* is blocked or `_WALL_TO_BASE_DETOUR=3`+ steps longer than
  the through-wall path, and team_bombs >= `_WALL_BOMB_MIN_BOMBS=5`. Reaches
  attack range fast instead of pathing the long way.
- A/B after both changes (3 paired seeds × 20 rounds, vs old enemies):
  NEW 209.4/197.3/228.7 vs OLD 180.1/143.7/166.2 → NEW wins 3/3, +29.7% total.

## CAUTION: baseline isolation
Both ae_manager.py and ae_manager_old.py import the SAME scripts/belief_state.py
(NOT belief_state_old.py, despite the name). So any edit to belief_state.py
affects the "old" baseline too and corrupts the A/B. To change belief_state.py
for the new bot only, first redirect ae_manager_old.py's imports to
belief_state_old.py (the byte-identical frozen copy). Prefer making changes in
ae_manager.py.

## Three-tier A/B (old / new / newer)
`test_ae_local.py --our {old,new,newer}` now supports three bot lineages:
- `old` → ae_manager_old.py (frozen baseline; do NOT edit).
- `new` → ae_manager.py (current best; the comparison anchor).
- `newer` → ae_manager_new.py (experimental fork; ship to `new` only after
  winning ≥2/3 paired seeds vs `new` without offensive regression).

## ae_manager_new.py: bomb-uncertainty dodge (shipped pending promotion)
Fork of ae_manager.py that distinguishes bombs whose planting we directly
observed from bombs whose planting we missed:
- Track `self._confirmed_planted` in ae(): a bomb pos is confirmed iff it was
  visible last step with NO bomb and now has one (decoded from CH_ENEMY_BOMB
  in the agent_viewcone right after bsm.update).
- `_dodge_override` uses `effective_timer = timer if confirmed else 1` — for
  un-confirmed bombs (off-view drift, BSM decrement, pause-inference), the
  agent must flee any blast cell it's in and refuse to enter new blast cells,
  regardless of the observed timer.
- belief_state.py UNCHANGED (the planting-detection lives entirely in
  ae_manager_new.py — see "baseline isolation" above).
- A/B vs current `new` (3 paired seeds × 20 rounds, vs old enemies):
  NEWER 229.2 / 206.7 / 213.5 vs NEW 193.3 / 178.4 / 212.2 → newer wins 3/3,
  +11.2% total. Instrumentation: standing-in-blast 17.5%→16.1%; damage rate
  stable; score gain likely from better survival in ambiguous-bomb situations.

## scripts/analyze_decisions.py: honest non-relocating
"movement-intent steps that didn't relocate" now excludes action=PLACE_BOMB —
planting a bomb is productive, not movement waste. Label updated to
"(excl. PLACE_BOMB)". The EXCESS stationary breakdown (turn vs bomb) is
unchanged.

## Defend-home mode: TEMPORARILY DISABLED
`_DEFEND_MODE_ENABLED = False` in both ae_manager.py and ae_manager_new.py.
The flag gates `defend_mode` in `ae()` AND the `home = ...` branch inside
`_post_bases_target` (forcing `home = None` so the simple fallback — attack
closest enemy → mission → resource → frontier — runs when all enemy bases are
destroyed). All other defend-mode infrastructure (`_DEFEND_THREAT_RADIUS`,
`_enemies_in_base_view`, `_nearest_leashed_tile`, Phase 5 skip, idle-hold guard)
is still present and reactivates on flipping the constant back to True.

Same-session A/B vs old enemies (3 paired seeds × 20 rounds):
  defend OFF 193.4 / 227.3 / 294.7  vs  defend ON 187.2 / 246.9 / 189.6
  → OFF wins 2/3 seeds, +14.7% total. (Initial small-sample test, noisy.)

COMPREHENSIVE PAIRED TEST (5 seeds × 30 rounds = 150 eps per condition):
  defend OFF: 239.0 / 235.6 / 250.7 / 242.5 / 236.5  (mean 240.85)
  defend ON : 205.5 / 214.4 / 238.7 / 225.8 / 198.8  (mean 216.65)
  → OFF wins 5/5 seeds, per-seed gaps +5% to +19%, total **+11.2%**.
  Well past the ~7% single-run noise floor. Decisive: defend mode (as
  implemented) is harmful vs `old` enemies — likely because it parks the bot
  at home when enemies are still farmable. Keep `_DEFEND_MODE_ENABLED = False`.
  Caveats: only tested vs `old` enemies; stronger opponents may shift this.

## watch.py: customisable our/enemies
`python3.12 -m scripts.watch --our {new,newer,old,random} --enemies {…}` mirrors
test_ae_local.py's convention. Use it to visually inspect a specific matchup
(`--replay-dir replays` records an mp4 in the given dir; default is live window).
