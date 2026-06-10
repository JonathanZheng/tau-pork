"""AEManager — pure-algorithmic Bomberman agent.

Per-step decision pipeline (strict priority — first phase to return wins):

  Phase 0   One-shot init (step 0): pick `self.target_base` from the two
            angular-neighbor ring-predicted enemy bases, disambiguated by
            first-viewcone wall density.

  Phase 1   Persistent state update — BSM walls/tiles/visibility, enemy-base
            sync, wall-bomb clearance bookkeeping, enemy-identity tracking
            (per-enemy last movement vectors).

  Phase 2   Survival — combine BSM-persistent enemy-bomb dict with viewcone
            sightings; pick a scored escape anchor (farm/route-aware, avoids
            the confrontation tile) and commit to it until reached.  Base-blast
            bias applies only in burst mode.

  Phase 3   Offensive bombs.
            3A: any known enemy base in our blast range (LOS-confirmed), cap
                at `_BOMBS_TO_KILL_BASE` per base.
            3B: opportunistic enemy kill.  BFS the enemy's shortest path
                to any non-blast cell.  Two gates:
                  team_bombs ≥ 5 → bomb if escape distance ≥ timer.
                  team_bombs < 5 → bomb only if escape distance > timer.
                Last-vector hint adds +1 to escape distance when the enemy's
                last move was AWAY from their only safe direction.

  Phase 4   Movement target selection — detour-for-rewards sized by bomb supply.
            Finish mode (one bomb left on focus_base): direct base path when
            stocked; tight regen-farm leash when empty.  Otherwise: 0 bombs →
            nearest resource; ≤2 bombs → +4 detour; ≤4 → +2; ≥5 → +1.

  Phase 5   Wall-clearing bomb — only when team_bombs ≥ 5, an A*-blocking
            destructible sits on the path, and the safety gate passes (no
            new opening closer to ally base, low enemy probability nearby).

  Phase 6   A* first-step toward movement target; legality fallback to STAY.
"""

from __future__ import annotations

import heapq
import json
import math
import os
from collections import deque

import numpy as np

from scripts.belief_state_gpt import (
    CH_ENEMY_AGENT,
    CH_ENEMY_BOMB,
    CH_VISIBLE,
    BeliefStateManager,
    TileState,
    WALL_DX,
    WALL_DY,
    _world_coords_for_viewcone,
)
from til_environment.helpers import supercover_line

# ── action indices ────────────────────────────────────────────────────────────
FORWARD    = 0
BACKWARD   = 1
TURN_LEFT  = 2
TURN_RIGHT = 3
STAY       = 4
PLACE_BOMB = 5

# ── env constants (mirroring bomberman_config.yaml defaults) ──────────────────
_GRID_SIZE          = 16
_VC_LEFT            = 2
_VC_RIGHT           = 2
_VC_BEHIND          = 2
_VC_AHEAD           = 4
_BASE_VISION_RADIUS = 3
_BLAST_RADIUS       = 2
_BOMB_TIMER         = 4            # bomberman_config.yaml entities.bomb.timer
_NUM_TEAMS          = 6
_BOMBS_TO_KILL_BASE = 5            # base HP 100 / bomb damage 20

# Phase 5 wall-bomb supply gate — protect supply per priority "reach base with ≥5".
_WALL_BOMB_MIN_BOMBS = 5
# Near-base breakthrough: blast destructible walls shielding the target base so
# we reach attack range fast instead of pathing the long way around.
_WALL_TO_BASE_NEAR   = 2   # only bomb walls within this Chebyshev of target base
_WALL_TO_BASE_DETOUR = 4   # trigger only if the walls-respecting path is this
                           # many+ steps longer than the through-wall path

# Tile reward values (bomberman_config.yaml rewards section).
_TILE_REWARD_RESOURCE = 2.0
_TILE_REWARD_MISSION  = 5.0

# Defend-home mode (active once all enemy bases are destroyed).
# TEMPORARILY DISABLED to A/B-test whether removing it improves performance.
# Flip back to True to restore the leashed intercept + farm + idle-hold logic;
# the `_post_bases_target` fallback (attack closest enemy → mission → resource
# → frontier) is what runs when this is False.
_DEFEND_MODE_ENABLED  = False
_DEFEND_THREAT_RADIUS = _BLAST_RADIUS + 2   # engage enemies within this of base
_DEFEND_FARM_LEASH    = _BASE_VISION_RADIUS  # only farm tiles within this of base

# Movement-target hysteresis. The heuristic re-picks the movement target every
# step; between near-equidistant static tiles (farm/base) the choice flips, so
# the agent turns toward one then the other and never commits — ~40% of moves
# were non-relocating turns. Commit to the chosen static target until reached
# or consumed; switch only if a fresh target is clearly closer.
_TARGET_SWITCH_MARGIN = 2    # adopt a new static target only if >=2 cells closer
_TARGET_COMMIT_MAX    = 6    # force a re-pick if a target stays unreached this long

# Blast-aware routing: extra path cost for entering an enemy-bomb blast cell.
# Higher = more willing to detour around danger; capped so we still push through
# when avoiding it would cost more than this many extra steps of progress.
_BLAST_DETOUR_PENALTY = 2

# Base-anchored farming. While ANY enemy base is still alive we keep the nearest
# base as the movement anchor and only farm tiles that lie within this many
# EXTRA steps of the direct agent→base path (features B/C: don't wander off to
# farm; stay near the base so we re-engage the moment a bomb regenerates, and
# only farm along the way to the next base). Bombs regen ~1 per 15 steps, so a
# moderate budget keeps the round-trip inside one regen window.
_ZERO_BOMB_FARM_BUDGET = 6
_EARLY_GAME_STEPS = 50

# Optimized escape: commit to a scored safe anchor instead of retracing the
# confrontation tile.  Penalise the standoff origin; prefer farm/route targets.
_ESCAPE_COMMIT_MAX    = 8
_ESCAPE_ORIGIN_PENALTY = 4

# Base-finish mode: target_base needs one more bomb — hold blast proximity,
# farm only on a tight leash until a bomb regenerates.
_FINISH_HP_THRESHOLD = 0.25   # ≤20 HP left on a 100-HP base (one bomb)
_FINISH_FARM_BUDGET  = 2      # max extra steps off agent→base for regen farm
_FINISH_PROXIMITY    = _BLAST_RADIUS + 2
_FINISH_LOCK_RADIUS  = _BLAST_RADIUS + 4   # keep finish after short dodge retreat

# ── observation dtype map ─────────────────────────────────────────────────────
_OBS_DTYPES: dict[str, type] = {
    "agent_viewcone":  np.float32,
    "base_viewcone":   np.float32,
    "direction":       np.int64,
    "location":        np.uint8,
    "base_location":   np.uint8,
    "health":          np.float32,
    "frozen_ticks":    np.int64,
    "base_health":     np.float32,
    "team_resources":  np.float32,
    "team_bombs":      np.int64,
    "step":            np.int64,
    "action_mask":     np.uint8,
}

_DIR_TO_D: dict[tuple[int, int], int] = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}


class AEManager:
    def __init__(self, num_teams: int = _NUM_TEAMS) -> None:
        # Number of teams in this env (= number of enemy bases the bot expects
        # to predict via rotational symmetry in _predict_enemy_bases). Default
        # 6 matches the canonical setup; smaller-map test harnesses pass 4.
        self.num_teams: int = num_teams
        self.bsm = BeliefStateManager(
            grid_size=_GRID_SIZE,
            vc_left=_VC_LEFT,
            vc_right=_VC_RIGHT,
            vc_behind=_VC_BEHIND,
            vc_ahead=_VC_AHEAD,
            base_vision_radius=_BASE_VISION_RADIUS,
        )

        # Multi-base tracking (also exposed to BSM for downstream reads).
        self.known_enemy_bases: set[tuple[int, int]] = set()
        self._predicted_bases: set[tuple[int, int]] = set()
        self._bases_predicted: bool = False
        self.bsm._known_enemy_bases_ref = self.known_enemy_bases
        self.bsm._predicted_bases_ref   = self._predicted_bases

        # Current attack target (picked in Phase 0, advanced when destroyed).
        self.target_base: tuple[int, int] | None = None

        # Active bombs on each base (base, expiry_step); cap at _BOMBS_TO_KILL_BASE
        # simultaneous in-flight bombs so we can re-bomb after detonation.
        self._base_bombs_active: list[tuple[tuple[int, int], int]] = []
        # Permanently mark bases that received their full bomb quota so we
        # never re-visit them after the active timers expire.
        self._bases_maxed: set[tuple[int, int]] = set()

        # Enemy identity tracking — per-enemy last movement vector for kill gate.
        self._prev_enemy_positions: set[tuple[int, int]] = set()
        self.last_vectors: dict[tuple[int, int], tuple[int, int]] = {}

        # Bomb inference: detect second bomb on same cell from movement pattern.
        self._enemy_pause_state: dict[tuple[int, int], tuple[int, int]] = {}
        self._enemy_pause_step: dict[tuple[int, int], int] = {}

        # Deadlock detection: track if last movement action actually moved us.
        self._last_pos: tuple[int, int] | None = None
        self._last_action: int = STAY
        # Consecutive ticks we attempted to act but our cell did not change.
        # Catches turn-in-place spins where _last_action is never FORWARD/BACK.
        self._stuck_count: int = 0
        # Bomb-planting confirmation. A bomb position is "confirmed" iff we
        # directly saw the planting event: the cell was visible last step with
        # no bomb, and a bomb appears this step. For un-confirmed bombs (BSM
        # off-view drift, inference, or re-acquired bombs) the observed timer
        # is treated as untrustworthy in _dodge_override → flee immediately.
        self._prev_visible_cells: set[tuple[int, int]] = set()
        self._prev_bomb_cells:    set[tuple[int, int]] = set()
        self._confirmed_planted:  set[tuple[int, int]] = set()
        self._new_confirmed_bombs: set[tuple[int, int]] = set()
        # Movement-target hysteresis (see _stabilize_target). Persist the chosen
        # static target across steps so we stop dithering between equal options.
        self._committed_target: tuple[int, int] | None = None
        self._committed_age: int = 0

        # Escape-anchor commitment: safe cell chosen for the current flee.
        self._escape_anchor: tuple[int, int] | None = None
        self._escape_origin: tuple[int, int] | None = None
        self._escape_age: int = 0

        # Last-seen normalized HP per enemy base (persists off-view).
        self._base_health: dict[tuple[int, int], float] = {}
        # Base locked for finish mode once one-bomb-left is detected in range.
        self._finish_locked_base: tuple[int, int] | None = None

        # Wall-bomb bookkeeping: which walls our most recent bomb will destroy.
        self._bomb_step: int = -1
        self._bomb_walls: list[tuple[int, int, int]] = []

        # Per-step blast-cell cache (cleared at top of every ae() call after
        # wall mutations are applied). Avoids repeating the Chebyshev+LOS
        # iteration for each bomb / candidate base / dodge candidate.
        self._blast_cache: dict[tuple[int, int], set[tuple[int, int]]] = {}

        # Debug-only: which phase produced the most recent action. Pure string
        # tag; never used in any decision logic. Read by microtest.py.
        self.last_phase: str = "init"

        # ── Decision instrumentation (observe-only) ──────────────────────────
        # OFF unless AE_INSTRUMENT=1. When on, writes one JSONL record per
        # decision (features + inferred macro-option + action) to
        # AE_INSTRUMENT_PATH for offline analysis of inefficiencies and to
        # build a (features, option, outcome) dataset for a future
        # hierarchical manager. NEVER influences any decision.
        self._instr_enabled = os.environ.get("AE_INSTRUMENT") == "1"
        self._instr_path = os.environ.get(
            "AE_INSTRUMENT_PATH", "logs/decisions.jsonl"
        )
        self._instr_id = f"{os.getpid()}-{id(self):x}"  # unique per agent
        self._instr_fp = None
        self._instr_step = -1
        self._instr_features: dict | None = None
        self._instr_target: tuple[int, int] | None = None

    # ─────────────────────────────────────────────────────────────────────────
    # Public entry point
    # ─────────────────────────────────────────────────────────────────────────

    def _finalize(
        self,
        agent_pos: tuple[int, int],
        action: int,
        current_enemies: list[tuple[int, int]],
        phase: str = "",
    ) -> int:
        """Update per-step persistent state and return the action.
        `phase` is a debug-only tag (e.g. "P3A", "P6.move") for logging."""
        self._prev_enemy_positions = set(current_enemies)
        self._last_pos = agent_pos
        self._last_action = int(action) if action is not None else STAY
        self.last_phase = phase
        if self._instr_enabled:
            self._instr_log(agent_pos, action, phase)
        return action

    def ae(self, observation: dict) -> int:
        obs  = self._reconstruct(observation)
        step = int(obs.get("step", 0))

        # ── Phase 1 — state update ───────────────────────────────────────────
        self.bsm.update(obs, step=step)
        self._sync_enemy_bases(obs, step)
        self._sync_base_health(obs)
        self._apply_bomb_clearance(step)
        self._base_bombs_active = [
            (b, exp) for b, exp in self._base_bombs_active if exp > step
        ]
        # Walls may have been mutated above; reset blast cache for this step.
        self._blast_cache.clear()

        # Bomb-planting confirmation: decode this step's agent viewcone for
        # visibility + bomb cells, then confirm bombs whose planting we just
        # observed (cell was visible last step with no bomb, now has a bomb).
        # Un-confirmed bombs will trigger immediate flee in _dodge_override.
        current_visible: set[tuple[int, int]] = set()
        current_bomb_cells: set[tuple[int, int]] = set()
        vc = obs.get("agent_viewcone")
        if vc is not None:
            vc = np.asarray(vc, dtype=np.float32)
            H, W = vc.shape[:2]
            ax0 = int(obs["location"][0])
            ay0 = int(obs["location"][1])
            dir0 = int(obs["direction"])
            wx_grid, wy_grid = _world_coords_for_viewcone(
                ax0, ay0, dir0, H, W, self.bsm.vc_left, self.bsm.vc_behind,
            )
            for r, c in zip(*np.where(vc[:, :, CH_VISIBLE] > 0.5)):
                wx, wy = int(wx_grid[r, c]), int(wy_grid[r, c])
                if 0 <= wx < _GRID_SIZE and 0 <= wy < _GRID_SIZE:
                    current_visible.add((wx, wy))
                    if vc[r, c, CH_ENEMY_BOMB] > 0.5:
                        current_bomb_cells.add((wx, wy))
        new_confirmed: set[tuple[int, int]] = set()
        for pos in current_bomb_cells:
            if pos in self._prev_visible_cells and pos not in self._prev_bomb_cells:
                self._confirmed_planted.add(pos)
                new_confirmed.add(pos)
            elif pos in self._prev_bomb_cells:
                # Stacked bomb on a watched cell — obs fuse resets; keep min fuse.
                self._confirmed_planted.add(pos)
                new_confirmed.add(pos)
        self._new_confirmed_bombs = new_confirmed
        # Drop bombs that no longer exist (exploded / cleared / dropped by BSM).
        self._confirmed_planted &= set(self.bsm.enemy_bombs.keys())
        self._prev_visible_cells = current_visible
        self._prev_bomb_cells = current_bomb_cells

        agent_pos  = (int(obs["location"][0]), int(obs["location"][1]))
        agent_dir  = int(obs["direction"])
        team_bombs = int(obs.get("team_bombs", 0))
        frozen     = int(obs.get("frozen_ticks", 0))

        raw_mask = np.asarray(
            obs.get("action_mask", np.ones(6, dtype=np.uint8)), dtype=bool
        )
        if not raw_mask.any():
            raw_mask[STAY] = True

        current_enemies = self._enemies_in_view(obs)
        self._track_enemies(current_enemies, step)

        # Deadlock detection. A move attempt that didn't change our cell is the
        # primary signal. But when an adjacent enemy blocks our target, we may
        # keep emitting *turn* actions (to re-orient) that never relocate us —
        # _last_action is then never FORWARD/BACKWARD, so the primary signal
        # alone misses it. Track consecutive no-progress ticks (any non-STAY
        # action) as a backup so the turn-in-place spin still trips the
        # anti-blocker bomb in Phase 3C.
        no_progress = self._last_pos is not None and agent_pos == self._last_pos
        if no_progress and self._last_action != STAY:
            self._stuck_count += 1
        else:
            self._stuck_count = 0
        movement_stuck = (
            (no_progress and self._last_action in (FORWARD, BACKWARD))
            or self._stuck_count >= 2
        )

        # Decision instrumentation: snapshot features now so every return path
        # (including the frozen short-circuit below) is captured. Target is
        # filled in after Phase 4 for movement decisions; bomb phases derive
        # their option from the phase tag alone.
        if self._instr_enabled:
            self._instr_step = step
            self._instr_target = None
            self._instr_features = self._extract_features(
                obs, agent_pos, agent_dir, team_bombs, frozen,
                current_enemies, movement_stuck, step,
            )

        # ── Phase 0 — one-shot target_base selection ─────────────────────────
        if self.target_base is None and self.known_enemy_bases:
            self.target_base = self._pick_initial_target_base(agent_pos)

        # If our target was destroyed, advance to next-nearest attackable base.
        if self.target_base is not None and self.target_base not in self.known_enemy_bases:
            self.target_base = self._nearest_attackable_base(agent_pos)

        # Quota maxed on target_base → pivot to the next attackable base.
        if (self.target_base is not None
                and self.target_base in self.known_enemy_bases
                and self._base_hits(self.target_base) >= _BOMBS_TO_KILL_BASE):
            alt = self._nearest_attackable_base(agent_pos)
            if alt is not None:
                self.target_base = alt

        # Frozen agents can only STAY.
        if frozen > 0:
            return self._finalize(agent_pos, STAY, current_enemies, "P1.frozen")

        focus_base = self._focus_base(agent_pos)
        burst_mode = self._is_burst_mode(agent_pos, current_enemies, focus_base)
        finish_mode = self._is_finish_mode(agent_pos, focus_base)

        # Defend-home mode: all enemy bases destroyed and we know our own base.
        # Read the permanent base viewcone so we spot threats near home even
        # when the agent's own viewcone faces away.
        defend_mode = (
            _DEFEND_MODE_ENABLED
            and (not self.known_enemy_bases)
            and (self.bsm.ally_base_pos is not None)
        )
        base_view_enemies = self._enemies_in_base_view(obs) if defend_mode else []

        # Late-game: all bases destroyed or all maxed out on bombs.
        if self.known_enemy_bases:
            _all_maxed = all(
                self._base_hits(b) >= _BOMBS_TO_KILL_BASE
                for b in self.known_enemy_bases
            )
        else:
            _all_maxed = False
        late_game = not self.known_enemy_bases or _all_maxed

        route_hint = self._escape_route_hint(
            agent_pos, burst_mode, team_bombs, finish_mode,
            self._committed_target or focus_base,
        )
        dodge_kw = dict(
            burst_mode=burst_mode, movement_target=route_hint, finish_mode=finish_mode,
        )

        # ── Phase 3A — bomb any known base in our blast range ────────────────
        bomb_action, base_to_count = self._maybe_bomb_base(
            agent_pos, team_bombs, raw_mask
        )
        if bomb_action is not None:
            final = self._dodge_override(
                agent_pos, agent_dir, bomb_action, raw_mask, current_enemies, **dodge_kw,
            )
            if final == PLACE_BOMB:
                if base_to_count is not None:
                    self._base_bombs_active.append(
                        (base_to_count, step + _BOMB_TIMER + 1)
                    )
                    if self._base_hits(base_to_count) >= _BOMBS_TO_KILL_BASE:
                        self._bases_maxed.add(base_to_count)
                self._record_bomb(agent_pos, step)
            phase = "P3A" if final == PLACE_BOMB else "P3A->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 3B — opportunistic enemy kill ──────────────────────────────
        kill_action = self._maybe_bomb_enemy(
            agent_pos, team_bombs, raw_mask, current_enemies
        )
        if kill_action is not None:
            final = self._dodge_override(
                agent_pos, agent_dir, kill_action, raw_mask, current_enemies, **dodge_kw,
            )
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            phase = "P3B" if final == PLACE_BOMB else "P3B->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 3C — anti-blocker bomb (break agent-collision deadlock) ────
        blocker_action = self._maybe_bomb_blocker(
            agent_pos, agent_dir, team_bombs, raw_mask, current_enemies, movement_stuck,
            step=step,
        )
        if blocker_action is not None:
            final = self._dodge_override(
                agent_pos, agent_dir, blocker_action, raw_mask, current_enemies, **dodge_kw,
            )
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            phase = "P3C" if final == PLACE_BOMB else "P3C->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 4 — movement target ────────────────────────────────────────
        target = self._pick_movement_target(
            agent_pos, team_bombs, burst_mode, finish_mode, current_enemies,
            base_view_enemies, step=step, late_game=late_game,
        )
        # Commit to a static target across steps to stop equidistant dithering.
        target = self._stabilize_target(agent_pos, target, team_bombs)
        if self._instr_enabled:
            self._instr_target = target

        # ── Phase 5 — wall-clearing bomb ─────────────────────────────────────
        # Skip in defend-mode: don't open walls that shield our own base.
        wall_action = None
        if not defend_mode:
            wall_action = self._maybe_bomb_wall_to_base(
                agent_pos, team_bombs, raw_mask
            )
            if wall_action is None and not burst_mode:
                wall_action = self._maybe_wall_bomb(
                    agent_pos, agent_dir, target, team_bombs, raw_mask
                )
        if wall_action is not None:
            final = self._dodge_override(
                agent_pos, agent_dir, wall_action, raw_mask, current_enemies,
                burst_mode=burst_mode,
                movement_target=self._escape_route_hint(
                    agent_pos, burst_mode, team_bombs, finish_mode, target,
                ),
                finish_mode=finish_mode,
            )
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            phase = "P5" if final == PLACE_BOMB else "P5->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 6 — move ───────────────────────────────────────────────────
        if defend_mode and target == agent_pos and raw_mask[STAY]:
            # Idle at home, nothing to chase or farm: hold position instead of
            # wandering via _move_toward's arbitrary-legal fallback.
            action = STAY
        else:
            action = self._move_toward(
                agent_pos, agent_dir, target, raw_mask, current_enemies,
            )
        evade_used = False
        collision_bombed = False

        # Preemptive collision handling: if our move would land on an enemy,
        # try a path around them first; if no alt path exists and we have a
        # bomb, plant it to clear the blocker (saves a wasted-collision turn
        # vs waiting for Phase 3C to fire next turn).
        if current_enemies:
            target_cell = self._target_cell(agent_pos, agent_dir, action)
            # Engage the collision handler when our move would step onto an
            # enemy, OR when we're deadlocked (turning/idling in place) with an
            # enemy adjacent — the latter is the freeze case where the chosen
            # action is a pointless turn that never trips the step-onto check.
            adjacent_enemy = any(
                max(abs(ex - agent_pos[0]), abs(ey - agent_pos[1])) <= 2
                for ex, ey in current_enemies
            )
            if target_cell in set(current_enemies) or (
                movement_stuck and adjacent_enemy
            ):
                alt_action = self._step_avoiding_enemies(
                    agent_pos, target, agent_dir, current_enemies, raw_mask
                )
                if alt_action is not None:
                    action = alt_action
                    evade_used = True
                elif team_bombs > 0 and raw_mask[PLACE_BOMB]:
                    action = PLACE_BOMB
                    collision_bombed = True
                # else: stuck with no recourse; the colliding action will
                # be a no-op and Phase 3C may handle it next turn.

        pre_dodge = action
        final = self._dodge_override(
            agent_pos, agent_dir, action, raw_mask, current_enemies,
            burst_mode=burst_mode,
            movement_target=self._escape_route_hint(
                agent_pos, burst_mode, team_bombs, finish_mode, target,
            ),
            finish_mode=finish_mode,
        )

        # Defer _record_bomb until dodge confirms (mirrors Phase 3A/3B/3C/5).
        if collision_bombed and final == PLACE_BOMB:
            self._record_bomb(agent_pos, step)

        if final != pre_dodge:
            phase = "P6->dodge"
        elif collision_bombed and final == PLACE_BOMB:
            phase = "P6.collision_bomb"
        elif evade_used:
            phase = "P6.evade"
        else:
            phase = "P6.move"
        return self._finalize(agent_pos, final, current_enemies, phase)

    def _base_hits(self, base: tuple[int, int]) -> int:
        """Count of active (non-expired) bombs on a base.
        Returns _BOMBS_TO_KILL_BASE if the base was permanently maxed."""
        if base in self._bases_maxed:
            return _BOMBS_TO_KILL_BASE
        return sum(1 for b, _ in self._base_bombs_active if b == base)

    def _nearest_attackable_base(
        self, agent_pos: tuple[int, int]
    ) -> tuple[int, int] | None:
        """Nearest base that hasn't received its full bomb quota yet."""
        candidates = [
            b for b in self.known_enemy_bases
            if self._base_hits(b) < _BOMBS_TO_KILL_BASE
        ]
        if not candidates:
            return None
        dists = self.bsm.bfs_distances(agent_pos)
        return min(
            candidates,
            key=lambda b: dists.get(
                b, abs(b[0] - agent_pos[0]) + abs(b[1] - agent_pos[1])
            ),
        )

    def _focus_base(self, agent_pos: tuple[int, int]) -> tuple[int, int] | None:
        """Primary attack anchor: target_base if still attackable, else nearest
        attackable base."""
        if (self.target_base is not None
                and self.target_base in self.known_enemy_bases
                and self._base_hits(self.target_base) < _BOMBS_TO_KILL_BASE):
            return self.target_base
        return self._nearest_attackable_base(agent_pos)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 0 — pick initial target base
    # ─────────────────────────────────────────────────────────────────────────

    def _pick_initial_target_base(
        self, agent_pos: tuple[int, int]
    ) -> tuple[int, int] | None:
        """Choose between the two angular-neighbor predicted bases by counting
        confirmed wall edges in viewcone cells lying in the half-plane toward
        each candidate. Pick the one with fewer walls; tie → CCW.
        """
        bases = list(self.known_enemy_bases)
        if not bases:
            return None

        ax, ay = agent_pos
        bases.sort(key=lambda b: (b[0] - ax) ** 2 + (b[1] - ay) ** 2)
        candidates = bases[:2]
        if len(candidates) == 1:
            return candidates[0]

        def wall_score(base: tuple[int, int]) -> int:
            bx, by = base
            vx, vy = bx - ax, by - ay
            total = 0
            for cx in range(_GRID_SIZE):
                for cy in range(_GRID_SIZE):
                    if not self.bsm.cell_seen[cx, cy]:
                        continue
                    if (cx - ax) * vx + (cy - ay) * vy <= 0:
                        continue
                    for d in range(4):
                        if (self.bsm.walls_known[cx, cy, d]
                                and self.bsm.walls_present[cx, cy, d]):
                            total += 1
            return total

        sa = wall_score(candidates[0])
        sb = wall_score(candidates[1])
        if sa < sb:
            return candidates[0]
        if sb < sa:
            return candidates[1]
        # Tie → CCW (smaller atan2 angle from agent).
        return min(candidates, key=lambda b: math.atan2(b[1] - ay, b[0] - ax))

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 1b — enemy identity / vector tracking
    # ─────────────────────────────────────────────────────────────────────────

    def _track_enemies(self, current_enemies: list[tuple[int, int]], step: int) -> None:
        """Match current-frame enemies to last-frame via greedy nearest neighbour
        (Chebyshev ≤ 2). Populate self.last_vectors[(x,y)] = (dx,dy).
        Also infer second bomb if enemy pauses on a known bomb cell and resumes.
        """
        new_vectors: dict[tuple[int, int], tuple[int, int]] = {}
        used: set[tuple[int, int]] = set()
        matched_prev = set()

        for ep in current_enemies:
            best = None
            best_d = 3
            for pp in self._prev_enemy_positions:
                if pp in used:
                    continue
                d = max(abs(ep[0] - pp[0]), abs(ep[1] - pp[1]))
                if d < best_d:
                    best_d, best = d, pp
            if best is not None:
                used.add(best)
                new_vectors[ep] = (ep[0] - best[0], ep[1] - best[1])
                matched_prev.add(best)

                # Bomb inference: check if enemy paused and resumed.
                if best in self._enemy_pause_state and ep != best:
                    resume_vec = (ep[0] - best[0], ep[1] - best[1])
                    if resume_vec == self._enemy_pause_state[best]:
                        # Resumed in same direction → second bomb inferred.
                        existing_timer = self.bsm.enemy_bombs.get(best, _BOMB_TIMER)
                        self.bsm.enemy_bombs[best] = min(existing_timer, _BOMB_TIMER - 1)
                    del self._enemy_pause_state[best]
                    del self._enemy_pause_step[best]
                elif best not in self._enemy_pause_state:
                    # Check if enemy is pausing ON a bomb cell.
                    if ep == best and best in self.bsm.enemy_bombs:
                        pre_vec = self.last_vectors.get(best)
                        if pre_vec and pre_vec != (0, 0):
                            self._enemy_pause_state[best] = pre_vec
                            self._enemy_pause_step[best] = step

        self.last_vectors = new_vectors

        # Prune stale pause entries (older than 2 steps).
        for pos in list(self._enemy_pause_step):
            if step - self._enemy_pause_step[pos] > 2:
                del self._enemy_pause_state[pos]
                del self._enemy_pause_step[pos]

    # ─────────────────────────────────────────────────────────────────────────
    # Burst mode — ≤ 1 enemy near target_base → drop conservation
    # ─────────────────────────────────────────────────────────────────────────

    def _is_burst_mode(
        self,
        agent_pos: tuple[int, int],
        current_enemies: list[tuple[int, int]],
        focus_base: tuple[int, int] | None = None,
    ) -> bool:
        """True when we're in focus-base blast range with ≤ 1 enemy nearby.
        In this state, skip wall bombs and detours to maximize base damage."""
        base = focus_base if focus_base is not None else self._focus_base(agent_pos)
        if base is None:
            return False
        bx, by = base
        if max(abs(agent_pos[0] - bx), abs(agent_pos[1] - by)) > _BLAST_RADIUS:
            return False
        nearby = sum(
            1 for (ex, ey) in current_enemies
            if max(abs(ex - bx), abs(ey - by)) <= 5
        )
        return nearby <= 1

    def _sync_base_health(self, obs: dict) -> None:
        """Persist normalized HP for visible enemy bases."""
        from scripts.belief_state import CH_ENEMY_BASE, CH_ENEMY_BASE_HEALTH
        vc = obs.get("agent_viewcone")
        if vc is None:
            return
        vc = np.asarray(vc, dtype=np.float32)
        H, W = vc.shape[:2]
        ax = int(obs["location"][0])
        ay = int(obs["location"][1])
        direction = int(obs["direction"])
        wx_grid, wy_grid = _world_coords_for_viewcone(
            ax, ay, direction, H, W, self.bsm.vc_left, self.bsm.vc_behind,
        )
        g = _GRID_SIZE
        for r, c in zip(*np.where(vc[:, :, CH_VISIBLE] > 0.5)):
            wx, wy = int(wx_grid[r, c]), int(wy_grid[r, c])
            if not (0 <= wx < g and 0 <= wy < g):
                continue
            if vc[r, c, CH_ENEMY_BASE] > 0.5:
                self._base_health[(wx, wy)] = float(vc[r, c, CH_ENEMY_BASE_HEALTH])

    def _base_health_at(self, base: tuple[int, int]) -> float | None:
        return self._base_health.get(base)

    def _one_bomb_left(self, base: tuple[int, int]) -> bool:
        hp = self._base_health_at(base)
        hits = self._base_hits(base)
        return (
            (hp is not None and hp <= _FINISH_HP_THRESHOLD)
            or hits >= _BOMBS_TO_KILL_BASE - 1
        )

    def _is_finish_mode(
        self,
        agent_pos: tuple[int, int],
        focus_base: tuple[int, int] | None,
    ) -> bool:
        """True when focus_base needs one bomb to die and we are still engaged."""
        if focus_base is None or focus_base not in self.known_enemy_bases:
            self._finish_locked_base = None
            return False
        if focus_base in self._bases_maxed:
            self._finish_locked_base = None
            return False
        if self._base_hits(focus_base) >= _BOMBS_TO_KILL_BASE:
            self._finish_locked_base = None
            return False
        if not self._one_bomb_left(focus_base):
            self._finish_locked_base = None
            return False
        bx, by = focus_base
        dist = max(abs(agent_pos[0] - bx), abs(agent_pos[1] - by))
        if dist <= _FINISH_PROXIMITY:
            self._finish_locked_base = focus_base
        if self._finish_locked_base == focus_base:
            return True
        return False

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 2 — danger cells (combine persistent BSM + viewcone)
    # ─────────────────────────────────────────────────────────────────────────

    def _danger_cells(self) -> set[tuple[int, int]]:
        """All cells covered by any tracked enemy bomb (all timers)."""
        danger: set[tuple[int, int]] = set()
        for (bx, by), ticks in self.bsm.enemy_bombs.items():
            danger |= self._blast_cells_from((bx, by))
        return danger

    def _escape_dist(self, pos: tuple[int, int], blast: set[tuple[int, int]], current_enemies: list[tuple[int, int]] = None) -> int:
        """BFS distance from pos to nearest cell NOT in blast."""
        if pos not in blast:
            return 0
        visited = {pos}
        frontier = [pos]
        for dist in range(1, _GRID_SIZE * 2):
            next_f = []
            for cx, cy in frontier:
                for d in range(4):
                    if (self.bsm.walls_known[cx, cy, d]
                            and self.bsm.walls_present[cx, cy, d]):
                        continue
                    nx, ny = cx + WALL_DX[d], cy + WALL_DY[d]
                    if not (0 <= nx < _GRID_SIZE and 0 <= ny < _GRID_SIZE):
                        continue
                    nb = (nx, ny)
                    if nb in visited:
                        continue
                    if current_enemies and nb in current_enemies:
                        continue
                    visited.add(nb)
                    if nb not in blast:
                        return dist
                    next_f.append(nb)
            frontier = next_f
            if not frontier:
                break
        return 999

    def _escape_route_hint(
        self,
        agent_pos: tuple[int, int],
        burst_mode: bool,
        team_bombs: int,
        finish_mode: bool,
        fallback: tuple[int, int] | None,
    ) -> tuple[int, int] | None:
        """Route target for scoring escape anchors — prefer farm detours when
        not in burst/finish mode so flee corridors align with economy pathing."""
        if burst_mode or fallback is None:
            return fallback
        if finish_mode and fallback in self.known_enemy_bases:
            if team_bombs == 0:
                detour = self._pick_detour_tile(agent_pos, fallback, _FINISH_FARM_BUDGET)
                return detour if detour is not None else fallback
            return fallback
        if finish_mode:
            return fallback
        if fallback not in self.known_enemy_bases:
            return fallback
        if team_bombs == 0:
            budget = _ZERO_BOMB_FARM_BUDGET
        elif team_bombs >= 5:
            budget = 1
        elif team_bombs <= 2:
            budget = 4
        else:
            budget = 2
        detour = self._pick_detour_tile(agent_pos, fallback, budget)
        return detour if detour is not None else fallback

    def _effective_timer(self, bomb_pos: tuple[int, int]) -> int:
        timer = self.bsm.enemy_bombs[bomb_pos]
        confirmed = bomb_pos in self._confirmed_planted
        return timer if confirmed else max(1, timer - 1)

    def _min_effective_timer(self) -> int:
        if not self.bsm.enemy_bombs:
            return 0
        return min(self._effective_timer(p) for p in self.bsm.enemy_bombs)

    def _clear_escape_state(self) -> None:
        self._escape_anchor = None
        self._escape_origin = None
        self._escape_age = 0

    def _escape_commitment_active(self, agent_pos: tuple[int, int]) -> bool:
        return (
            self._escape_anchor is not None
            and agent_pos != self._escape_anchor
            and self._escape_age < _ESCAPE_COMMIT_MAX
        )

    def _enumerate_safe_anchors(
        self,
        agent_pos: tuple[int, int],
        danger: set[tuple[int, int]],
        current_enemies: list[tuple[int, int]] | None,
        fuse_cap: int,
    ) -> list[tuple[tuple[int, int], int]]:
        """All danger-free cells reachable within fuse_cap steps."""
        if agent_pos not in danger:
            return [(agent_pos, 0)]
        visited: set[tuple[int, int]] = {agent_pos}
        frontier = [agent_pos]
        anchors: list[tuple[tuple[int, int], int]] = []
        for depth in range(1, fuse_cap + 1):
            next_f: list[tuple[int, int]] = []
            for cx, cy in frontier:
                for d in range(4):
                    if (self.bsm.walls_known[cx, cy, d]
                            and self.bsm.walls_present[cx, cy, d]):
                        continue
                    nx, ny = cx + WALL_DX[d], cy + WALL_DY[d]
                    if not (0 <= nx < _GRID_SIZE and 0 <= ny < _GRID_SIZE):
                        continue
                    nb = (nx, ny)
                    if nb in visited:
                        continue
                    if current_enemies and nb in current_enemies:
                        continue
                    visited.add(nb)
                    if nb not in danger:
                        anchors.append((nb, depth))
                    else:
                        next_f.append(nb)
            if not next_f:
                break
            frontier = next_f
        return anchors

    def _score_escape_anchor(
        self,
        agent_pos: tuple[int, int],
        anchor: tuple[int, int],
        depth: int,
        burst_mode: bool,
        finish_mode: bool,
        route_target: tuple[int, int] | None,
    ) -> float:
        ax, ay = anchor
        agx, agy = agent_pos
        score = -depth * 0.25
        if route_target is not None:
            dists = self.bsm.bfs_distances(anchor)
            d = dists.get(
                route_target,
                abs(route_target[0] - ax) + abs(route_target[1] - ay),
            )
            score -= d
            agent_route = max(abs(agx - route_target[0]), abs(agy - route_target[1]))
            anchor_route = max(abs(ax - route_target[0]), abs(ay - route_target[1]))
            if anchor_route > agent_route + 1:
                score -= 4.0
        if finish_mode:
            base = route_target if route_target in self.known_enemy_bases else self.target_base
            if base is not None:
                score -= max(abs(ax - base[0]), abs(ay - base[1])) * 2.0
                if self._in_base_blast(anchor, base):
                    score += 8.0
        elif anchor in self.bsm.known_missions:
            score += _TILE_REWARD_MISSION * 1.5
        elif anchor in self.bsm.known_resources:
            score += _TILE_REWARD_RESOURCE * 2.5
        elif anchor in self.bsm.known_recons:
            score += 1.5
        for r in self.bsm.known_resources:
            if max(abs(r[0] - ax), abs(r[1] - ay)) <= 1:
                score += 1.0
        if self._escape_origin is not None and anchor == self._escape_origin:
            score -= _ESCAPE_ORIGIN_PENALTY if not finish_mode else 1.0
        if self._last_pos is not None and anchor == self._last_pos:
            score -= 3.0
        if (not finish_mode and self.target_base is not None
                and self._in_base_blast(anchor, self.target_base)):
            score += 3.0 if burst_mode else -2.0
        return score

    def _pick_escape_anchor(
        self,
        agent_pos: tuple[int, int],
        danger: set[tuple[int, int]],
        current_enemies: list[tuple[int, int]] | None,
        burst_mode: bool,
        finish_mode: bool,
        route_target: tuple[int, int] | None,
    ) -> tuple[int, int] | None:
        fuse_cap = max(1, self._min_effective_timer())
        anchors = self._enumerate_safe_anchors(
            agent_pos, danger, current_enemies, fuse_cap,
        )
        if not anchors:
            return None
        best: tuple[int, int] | None = None
        best_score = -float('inf')
        best_depth = 1 << 30
        for cell, depth in anchors:
            s = self._score_escape_anchor(
                agent_pos, cell, depth, burst_mode, finish_mode, route_target,
            )
            if s > best_score or (s == best_score and depth < best_depth):
                best_score, best_depth, best = s, depth, cell
        return best

    def _ensure_escape_anchor(
        self,
        agent_pos: tuple[int, int],
        danger: set[tuple[int, int]],
        current_enemies: list[tuple[int, int]] | None,
        burst_mode: bool,
        finish_mode: bool,
        route_target: tuple[int, int] | None,
        must_flee: bool,
    ) -> None:
        if self._escape_age >= _ESCAPE_COMMIT_MAX:
            self._clear_escape_state()
            return
        if must_flee and self._escape_origin is None:
            self._escape_origin = agent_pos
        if (self._escape_anchor is None
                or self._escape_anchor in danger):
            self._escape_anchor = self._pick_escape_anchor(
                agent_pos, danger, current_enemies,
                burst_mode, finish_mode, route_target,
            )
            self._escape_age = 0

    def _step_toward_escape(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        goal: tuple[int, int],
        legal_safe: list[int],
    ) -> int | None:
        if not legal_safe:
            return None
        action = self.bsm.first_step_action(agent_pos, agent_dir, goal)
        if action is not None and action in legal_safe:
            return action
        dists = self.bsm.bfs_distances(goal)
        best_a: int | None = None
        best_score = -float('inf')
        for alt in legal_safe:
            if alt in (STAY, TURN_LEFT, TURN_RIGHT):
                continue
            t = self._target_cell(agent_pos, agent_dir, alt)
            d = dists.get(t, 1 << 30)
            score = -d
            if t in self.bsm.known_resources:
                score += 3.0
            elif t in self.bsm.known_missions:
                score += 5.0
            if score > best_score:
                best_score, best_a = score, alt
        if best_a is not None:
            return best_a
        for alt in legal_safe:
            if alt not in (STAY, TURN_LEFT, TURN_RIGHT):
                return alt
        return legal_safe[0]

    def _dodge_override(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        proposed: int,
        raw_mask: np.ndarray,
        current_enemies: list[tuple[int, int]] = None,
        *,
        burst_mode: bool = False,
        finish_mode: bool = False,
        movement_target: tuple[int, int] | None = None,
    ) -> int:
        if not self.bsm.enemy_bombs:
            self._clear_escape_state()
            return proposed

        danger = self._danger_cells()

        if (self._escape_anchor is not None
                and agent_pos == self._escape_anchor
                and agent_pos not in danger):
            self._clear_escape_state()

        def is_safe(action: int) -> bool:
            t_cell = self._target_cell(agent_pos, agent_dir, action)
            for bomb_pos in self.bsm.enemy_bombs:
                effective_timer = self._effective_timer(bomb_pos)
                if bomb_pos in self._new_confirmed_bombs:
                    effective_timer = max(1, effective_timer - 1)
                blast = self._blast_cells_from(bomb_pos)
                esc_target = self._escape_dist(t_cell, danger, current_enemies)
                entering_new = t_cell in blast and agent_pos not in blast
                margin = 1 if entering_new else 0
                if bomb_pos in self._new_confirmed_bombs and entering_new:
                    margin += 1
                if t_cell in blast and esc_target + margin >= effective_timer:
                    return False
            return True

        must_flee = False
        for bomb_pos in self.bsm.enemy_bombs:
            blast = self._blast_cells_from(bomb_pos)
            esc_current = self._escape_dist(agent_pos, danger, current_enemies)
            if agent_pos in blast and esc_current >= self._effective_timer(bomb_pos):
                must_flee = True
                break

        committing = self._escape_commitment_active(agent_pos)
        proposed_safe = is_safe(proposed)

        if not must_flee and proposed_safe and not committing:
            if agent_pos in danger:
                t_cell = self._target_cell(agent_pos, agent_dir, proposed)
                esc_current = self._escape_dist(agent_pos, danger, current_enemies)
                esc_target = self._escape_dist(t_cell, danger, current_enemies)
                if proposed not in (STAY, TURN_LEFT, TURN_RIGHT) and esc_target < esc_current:
                    return proposed
            else:
                return proposed

        self._ensure_escape_anchor(
            agent_pos, danger, current_enemies,
            burst_mode, finish_mode, movement_target, must_flee,
        )

        legal_safe: list[int] = []
        best_unsafe_action = proposed
        min_max_danger = float('inf')

        for alt in (FORWARD, BACKWARD, TURN_RIGHT, TURN_LEFT, STAY):
            if not raw_mask[alt]:
                continue
            t_cell = self._target_cell(agent_pos, agent_dir, alt)
            alt_safe = True
            action_max_danger = -float('inf')
            for bomb_pos in self.bsm.enemy_bombs:
                effective_timer = self._effective_timer(bomb_pos)
                if bomb_pos in self._new_confirmed_bombs:
                    effective_timer = max(1, effective_timer - 1)
                blast = self._blast_cells_from(bomb_pos)
                esc_target = self._escape_dist(t_cell, danger, current_enemies)
                entering_new = t_cell in blast and agent_pos not in blast
                margin = 1 if entering_new else 0
                if bomb_pos in self._new_confirmed_bombs and entering_new:
                    margin += 1
                if t_cell in blast:
                    danger_val = esc_target + margin - effective_timer
                    action_max_danger = max(action_max_danger, danger_val)
                    if danger_val >= 0:
                        alt_safe = False
            if alt_safe:
                legal_safe.append(alt)
            elif action_max_danger < min_max_danger:
                min_max_danger = action_max_danger
                best_unsafe_action = alt

        if not legal_safe:
            return best_unsafe_action

        anchor = self._escape_anchor
        if anchor is not None:
            step = self._step_toward_escape(agent_pos, agent_dir, anchor, legal_safe)
            if step is not None:
                self._escape_age += 1
                return step

        for alt in legal_safe:
            if self._target_cell(agent_pos, agent_dir, alt) not in danger:
                return alt

        return legal_safe[0]

    def _in_base_blast(
        self,
        cell: tuple[int, int],
        base: tuple[int, int],
    ) -> bool:
        return base in self._blast_cells_from(cell)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3A — bomb known enemy base
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_base(
        self,
        agent_pos: tuple[int, int],
        team_bombs: int,
        raw_mask: np.ndarray,
    ) -> tuple[int | None, tuple[int, int] | None]:
        """Returns (action, base_to_increment) — caller increments count only
        if dodge override doesn't cancel the PLACE_BOMB action."""
        if team_bombs <= 0 or not raw_mask[PLACE_BOMB]:
            return None, None
        ax, ay = agent_pos
        # Prefer focus_base, fall through to any other in-range known base.
        focus = self._focus_base(agent_pos)
        in_range: list[tuple[tuple[int, int], int, int, int]] = []
        for base in self.known_enemy_bases:
            bx, by = base
            if max(abs(ax - bx), abs(ay - by)) > _BLAST_RADIUS:
                continue
            if agent_pos != base and not (base in self._blast_cells_from(agent_pos)):
                continue
            hits = self._base_hits(base)
            if hits >= _BOMBS_TO_KILL_BASE:
                continue
            dists = self.bsm.bfs_distances(agent_pos)
            in_range.append((
                base,
                hits,
                dists.get(base, abs(bx - ax) + abs(by - ay)),
                0 if base == focus else 1,
            ))
        if not in_range:
            return None, None
        in_range.sort(key=lambda x: (x[1], x[3], x[2]))
        return PLACE_BOMB, in_range[0][0]

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3B — opportunistic enemy kill
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_enemy(
        self,
        agent_pos: tuple[int, int],
        team_bombs: int,
        raw_mask: np.ndarray,
        current_enemies: list[tuple[int, int]],
    ) -> int | None:
        if team_bombs <= 0 or not raw_mask[PLACE_BOMB]:
            return None
        # No friendly fire in this game: we may bomb enemies even when our own
        # base is within blast range (essential for defending the base).
        blast = self._blast_cells_from(agent_pos)
        for ex, ey in current_enemies:
            if (ex, ey) not in blast:
                continue
            vec = self.last_vectors.get((ex, ey))
            min_safe = self._enemy_min_safe_dist((ex, ey), blast, vec)

            if team_bombs >= 5:
                # High supply: bomb even if enemy can JUST escape playing perfectly.
                if min_safe >= _BOMB_TIMER:
                    return PLACE_BOMB
            else:
                # Low supply: only when enemy strictly cannot reach safety in time.
                if min_safe > _BOMB_TIMER:
                    return PLACE_BOMB
        return None

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3C — anti-blocker bomb (break agent-collision deadlock)
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_blocker(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        team_bombs: int,
        raw_mask: np.ndarray,
        current_enemies: list[tuple[int, int]],
        movement_stuck: bool,
        step: int = 0,
    ) -> int | None:
        """Plant a bomb when adjacent to an enemy agent.
        Step-gated: before _EARLY_GAME_STEPS, only bomb if stuck (conserve
        scarce bombs for bases). After, always bomb adjacent enemies."""
        if team_bombs <= 0 or not raw_mask[PLACE_BOMB]:
            return None
        if step < _EARLY_GAME_STEPS and not movement_stuck:
            return None
        ax, ay = agent_pos
        for ex, ey in current_enemies:
            if max(abs(ex - ax), abs(ey - ay)) == 1:
                return PLACE_BOMB
        return None

    def _enemy_min_safe_dist(
        self,
        enemy_pos: tuple[int, int],
        blast: set[tuple[int, int]],
        vector_hint: tuple[int, int] | None = None,
    ) -> int:
        """Shortest BFS distance from enemy_pos to any cell NOT in blast.
        Unknown walls are treated as passable (optimistic from enemy POV).
        Returns 999 if no safe cell reachable within `_BOMB_TIMER + 1` steps.
        Vector hint: if enemy's last move dot-product with the safe-cell
        direction is negative, add +1 to the returned distance.
        """
        if enemy_pos not in blast:
            return 0
        visited: set[tuple[int, int]] = {enemy_pos}
        frontier = [(enemy_pos, 0)]
        cap = _BOMB_TIMER + 1
        while frontier:
            next_f: list[tuple[tuple[int, int], int]] = []
            for (cx, cy), dist in frontier:
                if dist >= cap:
                    continue
                for d in range(4):
                    # Block ONLY confirmed structural walls.
                    if (self.bsm.walls_known[cx, cy, d]
                            and self.bsm.walls_present[cx, cy, d]
                            and not self.bsm.walls_destr[cx, cy, d]):
                        continue
                    nx, ny = cx + WALL_DX[d], cy + WALL_DY[d]
                    if not (0 <= nx < _GRID_SIZE and 0 <= ny < _GRID_SIZE):
                        continue
                    nb = (nx, ny)
                    if nb in visited:
                        continue
                    visited.add(nb)
                    new_dist = dist + 1
                    if nb not in blast:
                        if vector_hint is not None:
                            dot = (vector_hint[0] * (nx - enemy_pos[0])
                                   + vector_hint[1] * (ny - enemy_pos[1]))
                            if dot < 0:
                                new_dist += 1
                        return new_dist
                    next_f.append((nb, new_dist))
            frontier = next_f
        return 999

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 4 — movement target
    # ─────────────────────────────────────────────────────────────────────────

    def _pick_movement_target(
        self,
        agent_pos: tuple[int, int],
        team_bombs: int,
        burst_mode: bool = False,
        finish_mode: bool = False,
        current_enemies: list[tuple[int, int]] | None = None,
        base_threats: list[tuple[int, int]] | None = None,
        step: int = 0,
        late_game: bool = False,
    ) -> tuple[int, int] | None:
        """Bomb-supply-sized detour budget, anchored to the nearest live base.
        late_game (all bases gone or maxed): pure farming mode.
        Burst/finish mode forces direct base path (finish allows tight regen farm)."""
        # Late-game (all bases destroyed or maxed): pure farming.
        if late_game:
            return self._post_bases_target(
                agent_pos, current_enemies or [], base_threats or [], team_bombs
            )

        base = self._nearest_base(agent_pos) if self.known_enemy_bases else None
        # If we're standing on the nearest base, pick the next-nearest instead.
        if base == agent_pos:
            others = [b for b in self.known_enemy_bases if b != agent_pos]
            if others:
                dists = self.bsm.bfs_distances(agent_pos)
                base = min(
                    others,
                    key=lambda b: dists.get(
                        b, abs(b[0] - agent_pos[0]) + abs(b[1] - agent_pos[1])
                    ),
                )
            else:
                base = None
        if base is None:
            # No enemy base left at all → global value-farming / defend.
            return self._post_bases_target(
                agent_pos, current_enemies or [], base_threats or [], team_bombs
            )

        if finish_mode:
            if team_bombs > 0:
                return base
            detour = self._pick_detour_tile(agent_pos, base, _FINISH_FARM_BUDGET)
            return detour if detour is not None else base
        if team_bombs == 0:
            budget = _ZERO_BOMB_FARM_BUDGET
        elif burst_mode or team_bombs >= 5:
            budget = 0
        elif team_bombs <= 2:
            budget = 4
        else:
            budget = 2

        detour = self._pick_detour_tile(agent_pos, base, budget)
        return detour if detour is not None else base

    def _is_static_target(self, t: tuple[int, int] | None) -> bool:
        """True if `t` is a fixed world feature (enemy base, farm tile, or our
        base). Transient targets — enemy intercepts, exploration frontiers —
        are NOT static and must stay fully reactive (never committed)."""
        return t is not None and (
            t in self.known_enemy_bases
            or t in self.bsm.known_missions
            or t in self.bsm.known_resources
            or t in self.bsm.known_recons
            or t == self.bsm.ally_base_pos
        )

    def _stabilize_target(
        self, agent_pos: tuple[int, int], fresh: tuple[int, int] | None, team_bombs: int,
    ) -> tuple[int, int] | None:
        """Hysteresis over the movement target to stop the agent dithering
        between near-equidistant static tiles (the cause of ~40% non-relocating
        turn steps). Keep pursuing the committed target until we reach it, it is
        consumed/destroyed, or it goes stale; switch to a fresh target only if
        it is clearly closer. Only static targets are committed — transient
        intercept/frontier targets pass through unchanged so threat response
        stays reactive. Safety is unaffected: bomb/dodge phases run earlier and
        override movement regardless of this target."""
        prev = self._committed_target
        # Transient (or no) target → stay reactive, drop any commitment.
        if not self._is_static_target(fresh):
            self._committed_target = None
            self._committed_age = 0
            return fresh

        keep = prev
        if keep is not None and (
            keep == agent_pos                  # reached
            or not self._is_static_target(keep)  # consumed / destroyed / unknown
            or self._committed_age >= _TARGET_COMMIT_MAX  # stale safety valve
        ):
            keep = None
            
        if keep is not None and team_bombs == 0:
            if self.bsm.astar(agent_pos, keep) is None:
                through = self._astar_through_destr(agent_pos, keep)
                if through is not None and len(through) >= 2:
                    keep = None
                    
        if keep is not None and keep != fresh:
            d_keep = abs(keep[0] - agent_pos[0]) + abs(keep[1] - agent_pos[1])
            d_fresh = abs(fresh[0] - agent_pos[0]) + abs(fresh[1] - agent_pos[1])
            if d_fresh + _TARGET_SWITCH_MARGIN < d_keep:
                keep = fresh                   # fresh is clearly closer → switch
        chosen = keep if keep is not None else fresh
        self._committed_age = self._committed_age + 1 if chosen == prev else 0
        self._committed_target = chosen
        return chosen

    def _post_bases_target(
        self,
        agent_pos: tuple[int, int],
        current_enemies: list[tuple[int, int]],
        base_threats: list[tuple[int, int]],
        team_bombs: int,
    ) -> tuple[int, int] | None:
        """Movement target when all enemy bases are destroyed — defend home.

        Leashed to our own base: intercept enemies that can (or are about to)
        bomb the base, otherwise farm a nearby tile, otherwise hold at home.
        Distant enemies are ignored so we never get lured off the base.

        Threat geometry is recomputed every step from the live wall belief, so
        the danger set grows automatically as destructible walls around the
        base fall (the permanent base viewcone keeps that knowledge current).
        Survival from enemy bombs is still handled globally by _dodge_override.
        """
        # When defend-home mode is disabled, force pure-farming in the endgame.
        # Never chase enemy agents — tangling with them just trades bomb/freeze
        # damage for minimal reward. Farm the highest-value tiles and explore.
        home = self.bsm.ally_base_pos if _DEFEND_MODE_ENABLED else None
        if home is None:
            dists = self.bsm.bfs_distances(agent_pos)
            best_target = None
            best_score = -1.0

            enemy_set = set(current_enemies)
            for m in self.bsm.known_missions:
                d = dists.get(m)
                if d is not None:
                    near_enemy = any(
                        max(abs(m[0] - ex), abs(m[1] - ey)) <= 2
                        for ex, ey in enemy_set
                    )
                    score = 5.0 / (d + 1) * (0.5 if near_enemy else 1.0)
                    if score > best_score:
                        best_score, best_target = score, m

            for r in self.bsm.known_resources:
                d = dists.get(r)
                if d is not None:
                    near_enemy = any(
                        max(abs(r[0] - ex), abs(r[1] - ey)) <= 2
                        for ex, ey in enemy_set
                    )
                    score = 2.0 / (d + 1) * (0.5 if near_enemy else 1.0)
                    if score > best_score:
                        best_score, best_target = score, r

            for rc in self.bsm.known_recons:
                d = dists.get(rc)
                if d is not None:
                    near_enemy = any(
                        max(abs(rc[0] - ex), abs(rc[1] - ey)) <= 2
                        for ex, ey in enemy_set
                    )
                    score = 1.0 / (d + 1) * (0.5 if near_enemy else 1.0)
                    if score > best_score:
                        best_score, best_target = score, rc

            if best_target is not None:
                return best_target
            return self.bsm.center_biased_frontier(agent_pos)

        hx, hy = home
        # Cells from which an enemy bomb would hit the base (LOS + wall aware).
        danger = self._blast_cells_from(home)
        all_enemies = set(current_enemies) | set(base_threats)

        def cheb_home(p: tuple[int, int]) -> int:
            return max(abs(p[0] - hx), abs(p[1] - hy))

        # 1. DEFEND — intercept enemies on a danger cell or closing on the base.
        threats = [
            e for e in all_enemies
            if e in danger or cheb_home(e) <= _DEFEND_THREAT_RADIUS
        ]
        if threats:
            # Prefer enemies already in bombing position, then closest to base.
            return min(threats, key=lambda e: (0 if e in danger else 1,
                                               cheb_home(e)))

        # 2. FARM — best nearby tile within the leash (missions 5pt > resources).
        tile = self._nearest_leashed_tile(agent_pos, home)
        if tile is not None:
            return tile

        # 3. HOLD — nothing to do; return to / stay at the base.
        return home

    def _nearest_leashed_tile(
        self,
        agent_pos: tuple[int, int],
        home: tuple[int, int],
    ) -> tuple[int, int] | None:
        """Closest farm tile within _DEFEND_FARM_LEASH (Chebyshev) of the base.
        Missions (5pt) take priority over resources (2pt); returns None if no
        tile lies within the leash."""
        hx, hy = home
        ax, ay = agent_pos

        def within_leash(t: tuple[int, int]) -> bool:
            return max(abs(t[0] - hx), abs(t[1] - hy)) <= _DEFEND_FARM_LEASH

        for tiles in (self.bsm.known_missions, self.bsm.known_resources):
            near = [t for t in tiles if within_leash(t)]
            if near:
                return min(near, key=lambda t: max(abs(t[0] - ax),
                                                   abs(t[1] - ay)))
        return None

    def _pick_detour_tile(
        self,
        agent_pos: tuple[int, int],
        base: tuple[int, int],
        budget: int,
    ) -> tuple[int, int] | None:
        """Best reward / (extra-steps + 1) tile within the detour budget.

        Efficiency: replaces per-tile astar_distance(pos, base) with a single
        bfs_distances(base) call and O(1) dict lookups. Both methods use the
        same is_passable() wall policy, so distances are identical and the
        result selection is unchanged."""
        if budget <= 0:
            return None
        agent_dists = self.bsm.bfs_distances(agent_pos)
        direct = agent_dists.get(base)
        if direct is None:
            return None
        base_dists = self.bsm.bfs_distances(base)

        candidates: list[tuple[tuple[int, int], float, int]] = []
        for pos in self.bsm.known_resources:
            d_tile = agent_dists.get(pos)
            if d_tile is None:
                continue
            d_tb = base_dists.get(pos)
            if d_tb is None:
                continue
            extra = int(d_tile + d_tb - direct)
            if extra > budget:
                continue
            candidates.append((pos, _TILE_REWARD_RESOURCE, max(extra, 0)))
        for pos in self.bsm.known_missions:
            d_tile = agent_dists.get(pos)
            if d_tile is None:
                continue
            d_tb = base_dists.get(pos)
            if d_tb is None:
                continue
            extra = int(d_tile + d_tb - direct)
            if extra > budget:
                continue
            candidates.append((pos, _TILE_REWARD_MISSION, max(extra, 0)))
        for pos in self.bsm.known_recons:
            d_tile = agent_dists.get(pos)
            if d_tile is None:
                continue
            d_tb = base_dists.get(pos)
            if d_tb is None:
                continue
            extra = int(d_tile + d_tb - direct)
            if extra > budget:
                continue
            candidates.append((pos, 1.0, max(extra, 0)))

        if not candidates:
            return None
        candidates.sort(key=lambda c: c[1] / (c[2] + 1), reverse=True)
        best_ratio = candidates[0][1] / (candidates[0][2] + 1)
        top = [c for c in candidates if c[1] / (c[2] + 1) >= best_ratio * 0.85]
        return min(top, key=lambda c: agent_dists.get(c[0], 1 << 30))[0]

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 5 — wall-clearing bomb
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_wall_to_base(
        self,
        agent_pos: tuple[int, int],
        team_bombs: int,
        raw_mask: np.ndarray,
    ) -> int | None:
        """Blast a destructible wall shielding the target base to reach attack
        range fast, instead of pathing the long way around.

        Fires only when: we have a target enemy base; we hold >= _WALL_BOMB_MIN_BOMBS
        bombs; a KNOWN destructible in our blast range opens toward the base and
        lies within _WALL_TO_BASE_NEAR tiles of it; and the normal (walls-
        respecting) path to the base is blocked or >= _WALL_TO_BASE_DETOUR steps
        longer than the through-wall path (i.e. no straightforward path). No
        friendly fire, so opening the enemy base's wall ring is safe.
        """
        if (team_bombs < _WALL_BOMB_MIN_BOMBS
                or not raw_mask[PLACE_BOMB]
                or self._bomb_step >= 0):
            return None
        base = self.target_base
        if base is None or base not in self.known_enemy_bases:
            return None

        # Need a through-wall route to the base to know bombing actually helps.
        through = self._astar_through_destr(agent_pos, base)
        if not through or len(through) < 2:
            return None
        through_dist = len(through) - 1

        # "No straightforward path": walls-respecting A* is blocked, or detours
        # at least _WALL_TO_BASE_DETOUR steps longer than the through-wall route.
        normal = self.bsm.astar(agent_pos, base)
        if normal is not None and (len(normal) - 1) - through_dist < _WALL_TO_BASE_DETOUR:
            return None

        ax, ay = agent_pos
        bx, by = base
        agent_to_base = max(abs(ax - bx), abs(ay - by))
        # Find a known destructible in blast range that opens toward the base.
        for d in range(4):
            dx, dy = WALL_DX[d], WALL_DY[d]
            cx, cy = ax, ay
            hit_cell: tuple[int, int] | None = None
            for _ in range(_BLAST_RADIUS):
                if not (0 <= cx < _GRID_SIZE and 0 <= cy < _GRID_SIZE):
                    break
                if self.bsm.walls_known[cx, cy, d] and self.bsm.walls_present[cx, cy, d]:
                    if self.bsm.walls_destr[cx, cy, d]:
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < _GRID_SIZE and 0 <= ny < _GRID_SIZE:
                            hit_cell = (nx, ny)
                    break
                cx += dx; cy += dy
            if hit_cell is None:
                continue
            hx, hy = hit_cell
            # Wall opening must be near the base and bring us closer to it.
            if max(abs(hx - bx), abs(hy - by)) > _WALL_TO_BASE_NEAR:
                continue
            if max(abs(hx - bx), abs(hy - by)) >= agent_to_base:
                continue
            return PLACE_BOMB
        return None

    def _maybe_wall_bomb(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        target: tuple[int, int] | None,
        team_bombs: int,
        raw_mask: np.ndarray,
    ) -> int | None:
        if (team_bombs < _WALL_BOMB_MIN_BOMBS
                or not raw_mask[PLACE_BOMB]
                or target is None
                or self._bomb_step >= 0):
            return None
        ax, ay = agent_pos
        ally_base = self.bsm.ally_base_pos

        # Early exit: no known destructible in blast range.
        g = _GRID_SIZE
        r0 = max(0, ax - _BLAST_RADIUS); r1 = min(g, ax + _BLAST_RADIUS + 1)
        c0 = max(0, ay - _BLAST_RADIUS); c1 = min(g, ay + _BLAST_RADIUS + 1)
        if not np.any(
            self.bsm.walls_known[r0:r1, c0:c1, :]
            & self.bsm.walls_present[r0:r1, c0:c1, :]
            & self.bsm.walls_destr[r0:r1, c0:c1, :]
        ):
            return None

        if ally_base is not None:
            base_dists = self.bsm.get_base_dists()
            bx, by = ally_base
            agent_base_dist = base_dists.get(
                agent_pos, abs(ax - bx) + abs(ay - by)
            )
        else:
            base_dists = {}
            bx = by = 0
            agent_base_dist = _GRID_SIZE * 2

        safe_wall_dirs: list[int] = []
        for d in range(4):
            dx, dy = WALL_DX[d], WALL_DY[d]
            cx, cy = ax, ay
            hit_cell: tuple[int, int] | None = None
            for _ in range(_BLAST_RADIUS):
                if not (0 <= cx < _GRID_SIZE and 0 <= cy < _GRID_SIZE):
                    break
                edge_known   = self.bsm.walls_known[cx, cy, d]
                edge_present = self.bsm.walls_present[cx, cy, d]
                edge_destr   = self.bsm.walls_destr[cx, cy, d]
                if edge_known and edge_present:
                    if edge_destr:
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < _GRID_SIZE and 0 <= ny < _GRID_SIZE:
                            hit_cell = (nx, ny)
                    break
                cx += dx; cy += dy
            if hit_cell is None:
                continue

            nx, ny = hit_cell
            if ally_base is not None:
                new_base_dist = base_dists.get(
                    (nx, ny), abs(nx - bx) + abs(ny - by)
                )
                if new_base_dist < agent_base_dist:
                    return None
            safe_wall_dirs.append(d)

        if not safe_wall_dirs:
            return None

        # Case A: normal A* blocked → bomb if first step of through-destr path
        # crosses a destructible in safe_wall_dirs.
        normal_action = self.bsm.first_step_action(agent_pos, agent_dir, target)
        if normal_action is None:
            path = self._astar_through_destr(agent_pos, target)
            if path and len(path) >= 2:
                nx2, ny2 = path[1]
                d_step = _DIR_TO_D.get((nx2 - ax, ny2 - ay))
                if d_step in safe_wall_dirs:
                    return PLACE_BOMB

        # Case B: significant shortcut via destructible.
        path_normal  = self.bsm.astar(agent_pos, target)
        path_through = self._astar_through_destr(agent_pos, target)
        if (path_normal and path_through
                and (len(path_normal) - len(path_through)) >= 4):
            nx2, ny2 = path_through[1]
            d_step = _DIR_TO_D.get((nx2 - ax, ny2 - ay))
            if d_step in safe_wall_dirs:
                return PLACE_BOMB

        # Case C: facing direction is along the beeline to target.
        if agent_dir in safe_wall_dirs:
            tx, ty = target
            dx_to_t = tx - ax
            dy_to_t = ty - ay
            dominant: set[int] = set()
            if abs(dx_to_t) >= abs(dy_to_t) and dx_to_t != 0:
                dominant.add(0 if dx_to_t > 0 else 2)
            if abs(dy_to_t) >= abs(dx_to_t) and dy_to_t != 0:
                dominant.add(1 if dy_to_t > 0 else 3)
            if agent_dir in dominant:
                return PLACE_BOMB

        return None

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 6 — move
    # ─────────────────────────────────────────────────────────────────────────

    def _is_pincer_step(
        self,
        agent_pos: tuple[int, int],
        step_dir: int,
        enemies: list[tuple[int, int]],
    ) -> bool:
        """True if stepping in `step_dir` walks into a multi-enemy trap."""
        if len(enemies) < 2:
            return False
        ax, ay = agent_pos
        nx, ny = ax + WALL_DX[step_dir], ay + WALL_DY[step_dir]
        closer = 0
        for ex, ey in enemies:
            before = max(abs(ax - ex), abs(ay - ey))
            after = max(abs(nx - ex), abs(ny - ey))
            if after < before:
                closer += 1
        if closer >= 2:
            return True
        nearby = [
            (ex, ey) for ex, ey in enemies
            if max(abs(ex - nx), abs(ey - ny)) <= 3
        ]
        if len(nearby) < 2:
            return False
        for i, (e1x, e1y) in enumerate(nearby):
            for e2x, e2y in nearby[i + 1:]:
                if max(abs(e1x - nx), abs(e1y - ny)) > 3:
                    continue
                if max(abs(e2x - nx), abs(e2y - ny)) > 3:
                    continue
                if (e1x - nx) * (e2x - nx) < 0 or (e1y - ny) * (e2y - ny) < 0:
                    return True
        return False

    def _avoid_pincer_action(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        action: int,
        raw_mask: np.ndarray,
        enemies: list[tuple[int, int]] | None,
    ) -> int:
        if not enemies or len(enemies) < 2:
            return action
        if action in (STAY, TURN_LEFT, TURN_RIGHT, PLACE_BOMB):
            return action
        step_dir = (agent_dir if action == FORWARD else (agent_dir + 2) % 4)
        if not self._is_pincer_step(agent_pos, step_dir, enemies):
            return action
        for alt in (BACKWARD, TURN_LEFT, TURN_RIGHT, FORWARD):
            if not raw_mask[alt] or alt == action:
                continue
            if alt in (TURN_LEFT, TURN_RIGHT):
                return alt
            alt_dir = (agent_dir if alt == FORWARD else (agent_dir + 2) % 4)
            if not self._is_pincer_step(agent_pos, alt_dir, enemies):
                return alt
        return action

    def _move_toward(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        target: tuple[int, int] | None,
        raw_mask: np.ndarray,
        current_enemies: list[tuple[int, int]] | None = None,
    ) -> int:
        if target is not None and target != agent_pos:
            action = self._best_step(agent_pos, agent_dir, target, raw_mask, current_enemies)
            if action is not None:
                return self._avoid_pincer_action(
                    agent_pos, agent_dir, action, raw_mask, current_enemies,
                )
            # Backstop: original A* first-step (handles unknown-wall optimism).
            action = self.bsm.first_step_action(agent_pos, agent_dir, target)
            if action is not None and raw_mask[action]:
                return self._avoid_pincer_action(
                    agent_pos, agent_dir, action, raw_mask, current_enemies,
                )
        # Fallback: any non-STAY legal action so we don't park.
        for a in (FORWARD, TURN_RIGHT, TURN_LEFT, BACKWARD):
            if raw_mask[a]:
                return a
        return STAY

    def _best_step(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        target: tuple[int, int],
        raw_mask: np.ndarray,
        current_enemies: list[tuple[int, int]] | None = None,
    ) -> int | None:
        """Turn-minimizing first step along a shortest path to `target`.
        Adds enemy cells to the penalty map so we route around them proactively
        (avoids collision-waste turns)."""
        ax, ay = agent_pos
        danger = self._danger_cells() if self.bsm.enemy_bombs else set()
        if current_enemies:
            for ex, ey in current_enemies:
                if (ex, ey) != target and max(abs(ex - ax), abs(ey - ay)) <= 3:
                    danger.add((ex, ey))
        if danger:
            # Blast-aware routing: cost-to-target where entering an enemy blast
            # cell costs extra, so we route AROUND danger when the detour is
            # cheap (<= _BLAST_DETOUR_PENALTY longer) but still push through when
            # avoiding it would cost too much progress. Survival in the forced
            # case is handled later by _dodge_override.
            cost = self._blast_aware_dist(target, danger)
            if cost.get(agent_pos) is None:
                return None
            best = None
            best_dirs: list[int] = []
            for d in range(4):
                if not self.bsm.is_passable(ax, ay, d):
                    continue
                if current_enemies and len(current_enemies) >= 2 and self._is_pincer_step(agent_pos, d, current_enemies):
                    continue
                nb = (ax + WALL_DX[d], ay + WALL_DY[d])
                c_nb = cost.get(nb)
                if c_nb is None:
                    continue
                f = 1 + (_BLAST_DETOUR_PENALTY if nb in danger else 0) + c_nb
                if best is None or f < best:
                    best, best_dirs = f, [d]
                elif f == best:
                    best_dirs.append(d)
            return self._action_for_dirs(agent_dir, best_dirs, raw_mask)

        dist = self.bsm.bfs_distances(target)  # dist FROM target == dist TO it
        d_cur = dist.get(agent_pos)
        if d_cur is None or d_cur == 0:
            return None
        step_dirs = [
            d for d in range(4)
            if self.bsm.is_passable(ax, ay, d)
            and dist.get((ax + WALL_DX[d], ay + WALL_DY[d]), 1 << 30) == d_cur - 1
        ]
        if current_enemies and len(current_enemies) >= 2:
            safe_dirs = [d for d in step_dirs if not self._is_pincer_step(agent_pos, d, current_enemies)]
            if safe_dirs:
                step_dirs = safe_dirs
        return self._action_for_dirs(agent_dir, step_dirs, raw_mask)

    def _blast_aware_dist(
        self, source: tuple[int, int], danger: set[tuple[int, int]],
    ) -> dict[tuple[int, int], int]:
        """Dijkstra cost map to `source`, charging _BLAST_DETOUR_PENALTY extra
        for entering an enemy-blast cell. Symmetric cell penalty ⇒ usable as
        cost-to-target. Same wall policy as bfs_distances (is_passable)."""
        INF = 1 << 30
        dist: dict[tuple[int, int], int] = {source: 0}
        pq: list[tuple[int, tuple[int, int]]] = [(0, source)]
        while pq:
            c, cur = heapq.heappop(pq)
            if c > dist.get(cur, INF):
                continue
            cx, cy = cur
            for d in range(4):
                if not self.bsm.is_passable(cx, cy, d):
                    continue
                nb = (cx + WALL_DX[d], cy + WALL_DY[d])
                nc = c + 1 + (_BLAST_DETOUR_PENALTY if nb in danger else 0)
                if nc < dist.get(nb, INF):
                    dist[nb] = nc
                    heapq.heappush(pq, (nc, nb))
        return dist

    def _action_for_dirs(
        self, agent_dir: int, dirs: list[int], raw_mask: np.ndarray,
    ) -> int | None:
        """Lowest-turn legal action that steps in one of `dirs`.
        Preference: FORWARD (facing) > BACKWARD (opposite, no turn) > one turn."""
        if not dirs:
            return None
        dset = set(dirs)
        if agent_dir in dset and raw_mask[FORWARD]:
            return FORWARD
        if (agent_dir + 2) % 4 in dset and raw_mask[BACKWARD]:
            return BACKWARD
        # Need a single turn; choose deterministically by target heading.
        for d in sorted(dset):
            diff = (d - agent_dir) % 4
            if diff == 1 and raw_mask[TURN_RIGHT]:
                return TURN_RIGHT
            if diff == 3 and raw_mask[TURN_LEFT]:
                return TURN_LEFT
            if diff == 2:  # opposite, but BACKWARD illegal → rotate either way
                if raw_mask[TURN_RIGHT]:
                    return TURN_RIGHT
                if raw_mask[TURN_LEFT]:
                    return TURN_LEFT
        return None

    def _step_avoiding_enemies(
        self,
        start: tuple[int, int],
        goal: tuple[int, int] | None,
        agent_dir: int,
        enemies: list[tuple[int, int]],
        raw_mask: np.ndarray,
    ) -> int | None:
        """BFS from start to goal treating visible-enemy cells as impassable.
        Returns the first-step action toward the path, or None if no path or
        no enemies to avoid. Used as a fallback when stuck with 0 bombs.

        If `goal` is itself an enemy-occupied cell (e.g. an intercept/attack
        target), it can never be reached — we instead steer toward the
        reachable non-enemy cell nearest the goal so we still approach/pressure
        the target rather than freezing on the spot."""
        if goal is None or start == goal or not enemies:
            return None
        enemy_set = set(enemies)
        approach_to_enemy = goal in enemy_set
        # If start itself is enemy-blocked (can't happen — we're on start),
        # still proceed; we only block neighbour cells.
        visited: set[tuple[int, int]] = {start}
        parents: dict[tuple[int, int], tuple[int, int]] = {}
        queue: deque = deque([start])
        found = False
        while queue:
            cur = queue.popleft()
            if cur == goal:
                found = True
                break
            cx, cy = cur
            for d in range(4):
                if not self.bsm.is_passable(cx, cy, d):
                    continue
                nb = (cx + WALL_DX[d], cy + WALL_DY[d])
                if nb in visited or nb in enemy_set:
                    continue
                visited.add(nb)
                parents[nb] = cur
                queue.append(nb)
        if not found:
            if not approach_to_enemy:
                return None
            # Retarget to the reachable cell closest to the (blocked) goal.
            reachable = [c for c in visited if c != start]
            if not reachable:
                return None
            goal = min(
                reachable,
                key=lambda c: max(abs(c[0] - goal[0]), abs(c[1] - goal[1])),
            )
            if goal == start:
                return None
        # Walk back to the first cell adjacent to start.
        cur = goal
        while parents.get(cur) != start:
            prev = parents.get(cur)
            if prev is None:
                return None
            cur = prev
        # `cur` is adjacent to start. Get the action via bsm.first_step_action
        # — its internal A* will agree on the 1-step path through walls only.
        action = self.bsm.first_step_action(start, agent_dir, cur)
        if action is not None and raw_mask[action]:
            return action
        return None

    # ─────────────────────────────────────────────────────────────────────────
    # Decision instrumentation (observe-only; OFF unless AE_INSTRUMENT=1)
    # ─────────────────────────────────────────────────────────────────────────

    def _extract_features(
        self, obs, agent_pos, agent_dir, team_bombs, frozen,
        current_enemies, movement_stuck, step,
    ) -> dict:
        """Compact, BSM-derived feature vector describing the decision state.
        Pure read of belief state; never influences any action. Mirrors the
        macro-manager observation proposed for a future hierarchical policy."""
        ax, ay = agent_pos

        def cheb(p: tuple[int, int]) -> int:
            return max(abs(p[0] - ax), abs(p[1] - ay))

        # Enemy bases (our primary objective).
        bases = list(self.known_enemy_bases)
        if bases:
            nb = min(bases, key=cheb)
            base_dist, base_dx, base_dy = cheb(nb), nb[0] - ax, nb[1] - ay
        else:
            base_dist, base_dx, base_dy = -1, 0, 0
        target_base_hits = (
            self._base_hits(self.target_base)
            if self.target_base else 0
        )

        # Nearest visible enemy.
        enemy_dist = min((cheb(e) for e in current_enemies), default=-1)

        # Enemy bombs / immediate danger to us.
        ebombs = self.bsm.enemy_bombs
        min_bomb_ticks = min(ebombs.values()) if ebombs else -1
        n_bombs_near = sum(1 for b in ebombs if cheb(b) <= _BLAST_RADIUS + 2)
        in_blast_now = any(agent_pos in self._blast_cells_from(b) for b in ebombs)

        # Home / defense signals.
        home = self.bsm.ally_base_pos
        if home is not None:
            home_dist = max(abs(home[0] - ax), abs(home[1] - ay))
            danger = self._blast_cells_from(home)
            n_danger = len(danger)
            enemies_on_danger = sum(1 for e in current_enemies if e in danger)
        else:
            home_dist, n_danger, enemies_on_danger = -1, 0, 0

        # Farm tiles within mid-range.
        miss_near = sum(1 for m in self.bsm.known_missions if cheb(m) <= 5)
        res_near = sum(1 for r in self.bsm.known_resources if cheb(r) <= 5)

        health = obs.get("health")
        hp = float(np.ravel(health)[0]) if health is not None else -1.0

        return {
            "step": step,
            "pos_x": ax, "pos_y": ay, "dir": agent_dir,
            "bombs": team_bombs, "frozen": int(frozen), "hp": round(hp, 3),
            "stuck": int(movement_stuck),
            "n_enemy_bases": len(bases),
            "base_dist": base_dist, "base_dx": int(base_dx), "base_dy": int(base_dy),
            "target_base_hits": int(target_base_hits),
            "n_enemies": len(current_enemies), "enemy_dist": enemy_dist,
            "n_enemy_bombs": len(ebombs), "min_bomb_ticks": min_bomb_ticks,
            "n_bombs_near": n_bombs_near, "in_blast_now": int(in_blast_now),
            "home_dist": home_dist, "n_danger_cells": n_danger,
            "enemies_on_danger": enemies_on_danger,
            "missions_near": miss_near, "resources_near": res_near,
            "explore_frac": round(float(self.bsm.cell_seen.mean()), 4),
            "defend_mode": int((not self.known_enemy_bases) and home is not None),
        }

    def _infer_option(
        self, phase: str, target: tuple[int, int] | None,
        agent_pos: tuple[int, int],
    ) -> str:
        """Map the heuristic's chosen phase + movement target to the macro
        sub-goal a hierarchical manager would have selected. This is the label
        column of the (features, option, outcome) training dataset."""
        if phase.startswith("P1.frozen"):
            return "frozen"
        if "dodge" in phase:
            return "escape"
        if phase.startswith("P3A"):
            return "attack_base"
        if phase.startswith("P3B"):
            return "hunt_enemy"
        if phase.startswith("P3C") or phase == "P6.collision_bomb":
            return "break_blocker"
        if phase.startswith("P5"):
            return "wall_bomb"
        if phase == "P6.evade":
            return "evade"
        # P6.move / TERM / fallback → classify by the movement target.
        if target is None or target == agent_pos:
            return "idle"
        if target in self.known_enemy_bases:
            return "attack_base"
        if target in self.bsm.known_missions:
            return "farm_mission"
        if target in self.bsm.known_resources:
            return "farm_resource"
        if target == self.bsm.ally_base_pos:
            return "defend_home"
        return "explore"

    def _instr_log(
        self, agent_pos: tuple[int, int], action: int, phase: str,
    ) -> None:
        """Append one decision record as JSONL. Outcome (hp/pos/bombs deltas,
        reward) is derived offline by joining consecutive records per `id`."""
        feats = self._instr_features
        if feats is None:
            return
        rec = {
            "id": self._instr_id,
            "phase": phase,
            "action": int(action) if action is not None else STAY,
            "option": self._infer_option(phase, self._instr_target, agent_pos),
            "target": list(self._instr_target) if self._instr_target else None,
            **feats,
        }
        if self._instr_fp is None:
            os.makedirs(os.path.dirname(self._instr_path) or ".", exist_ok=True)
            self._instr_fp = open(self._instr_path, "a", buffering=1)
        self._instr_fp.write(json.dumps(rec) + "\n")

    # ─────────────────────────────────────────────────────────────────────────
    # Bomb bookkeeping (BSM clearance after our own bomb)
    # ─────────────────────────────────────────────────────────────────────────

    def _record_bomb(self, agent_pos: tuple[int, int], step: int) -> None:
        ax, ay = agent_pos
        self._bomb_step = step
        self._bomb_walls = []
        for d in range(4):
            cx, cy = ax, ay
            for _ in range(_BLAST_RADIUS):
                if not (0 <= cx < _GRID_SIZE and 0 <= cy < _GRID_SIZE):
                    break
                edge_known   = self.bsm.walls_known[cx, cy, d]
                edge_present = self.bsm.walls_present[cx, cy, d]
                edge_destr   = self.bsm.walls_destr[cx, cy, d]
                if edge_known and edge_present:
                    if edge_destr:
                        self._bomb_walls.append((cx, cy, d))
                    break
                cx += WALL_DX[d]
                cy += WALL_DY[d]

    def _apply_bomb_clearance(self, step: int) -> None:
        if self._bomb_step < 0:
            return
        if step == self._bomb_step + 1:
            for wax, way, wd in self._bomb_walls:
                self.bsm.walls_present[wax, way, wd] = False
                self.bsm.walls_destr[wax, way, wd]   = False
                nx = wax + WALL_DX[wd]; ny = way + WALL_DY[wd]
                od = (wd + 2) % 4
                if 0 <= nx < _GRID_SIZE and 0 <= ny < _GRID_SIZE:
                    self.bsm.walls_present[nx, ny, od] = False
                    self.bsm.walls_destr[nx, ny, od]   = False
        if step >= self._bomb_step + _BOMB_TIMER:
            self._bomb_step = -1
            self._bomb_walls = []

    # ─────────────────────────────────────────────────────────────────────────
    # Geometry / pathing helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _enemies_in_view(self, obs: dict) -> list[tuple[int, int]]:
        vc = obs.get("agent_viewcone")
        if vc is None:
            return []
        vc = np.asarray(vc, dtype=np.float32)
        H, W = vc.shape[:2]
        ax = int(obs["location"][0])
        ay = int(obs["location"][1])
        direction = int(obs["direction"])
        wx_grid, wy_grid = _world_coords_for_viewcone(
            ax, ay, direction, H, W, self.bsm.vc_left, self.bsm.vc_behind,
        )
        out: list[tuple[int, int]] = []
        for r, c in zip(*np.where(vc[:, :, CH_VISIBLE] > 0.5)):
            if vc[r, c, CH_ENEMY_AGENT] <= 0.5:
                continue
            wx, wy = int(wx_grid[r, c]), int(wy_grid[r, c])
            if 0 <= wx < _GRID_SIZE and 0 <= wy < _GRID_SIZE:
                out.append((wx, wy))
        return out

    def _enemies_in_base_view(self, obs: dict) -> list[tuple[int, int]]:
        """Enemy positions visible in the permanent base viewcone.

        The base viewcone is a fixed-orientation square centred on our base
        (no rotation), so world coords are base + (c - radius, r - radius) —
        mirroring BeliefState._update_base_viewcone. Lets us spot threats near
        home even when the agent's own viewcone faces away. Empty if the base
        is unknown or no base_viewcone is present."""
        if self.bsm.ally_base_pos is None:
            return []
        bv = obs.get("base_viewcone")
        if bv is None:
            return []
        bv = np.asarray(bv, dtype=np.float32)
        if bv.ndim < 3:
            return []
        bx, by = self.bsm.ally_base_pos
        radius = bv.shape[0] // 2
        out: list[tuple[int, int]] = []
        for r, c in zip(*np.where(bv[:, :, CH_VISIBLE] > 0.5)):
            if bv[r, c, CH_ENEMY_AGENT] <= 0.5:
                continue
            wx = bx + (int(c) - radius)
            wy = by + (int(r) - radius)
            if 0 <= wx < _GRID_SIZE and 0 <= wy < _GRID_SIZE:
                out.append((wx, wy))
        return out

    def _bsm_los(self, ox: int, oy: int, tx: int, ty: int) -> bool:
        """Check LOS from (ox, oy) to (tx, ty) using BSM wall state.
        Mirrors til_environment.helpers._los_to_tile but reads BSM walls.
        Treats unknown edges as passable (conservative).
        """
        if tx == ox and ty == oy:
            return True
        path = supercover_line(np.array([ox, oy]), np.array([tx, ty]))
        for i in range(len(path) - 1):
            cx, cy = path[i]
            nx, ny = path[i + 1]
            dx, dy = nx - cx, ny - cy
            if dx != 0 and dy != 0:
                h_dir = 0 if dx > 0 else 2
                v_dir = 1 if dy > 0 else 3
                h_blocked = (self.bsm.walls_known[cx, cy, h_dir] and self.bsm.walls_present[cx, cy, h_dir]) or (self.bsm.walls_known[nx, cy, v_dir] and self.bsm.walls_present[nx, cy, v_dir])
                v_blocked = (self.bsm.walls_known[cx, cy, v_dir] and self.bsm.walls_present[cx, cy, v_dir]) or (self.bsm.walls_known[cx, ny, h_dir] and self.bsm.walls_present[cx, ny, h_dir])
                if h_blocked and v_blocked:
                    return False
            else:
                d_val = 0 if dx == 1 else 1 if dy == 1 else 2 if dx == -1 else 3
                if self.bsm.walls_known[cx, cy, d_val] and self.bsm.walls_present[cx, cy, d_val]:
                    return False
        return True

    def _blast_cells_from(self, pos: tuple[int, int]) -> set[tuple[int, int]]:
        """Return all cells within Chebyshev radius with LOS to pos.
        Result is cached per-step in self._blast_cache (cleared at top of ae())."""
        cached = self._blast_cache.get(pos)
        if cached is not None:
            return cached
        px, py = pos
        cells = {pos}
        for tx in range(max(0, px - _BLAST_RADIUS), min(_GRID_SIZE, px + _BLAST_RADIUS + 1)):
            for ty in range(max(0, py - _BLAST_RADIUS), min(_GRID_SIZE, py + _BLAST_RADIUS + 1)):
                if (tx, ty) == pos:
                    continue
                if max(abs(tx - px), abs(ty - py)) <= _BLAST_RADIUS:
                    if self._bsm_los(px, py, tx, ty):
                        cells.add((tx, ty))
        self._blast_cache[pos] = cells
        return cells

    @staticmethod
    def _target_cell(
        agent_pos: tuple[int, int],
        agent_dir: int,
        action: int,
    ) -> tuple[int, int]:
        ax, ay = agent_pos
        if action == FORWARD:
            return (ax + WALL_DX[agent_dir], ay + WALL_DY[agent_dir])
        if action == BACKWARD:
            return (ax - WALL_DX[agent_dir], ay - WALL_DY[agent_dir])
        return agent_pos

    def _astar_through_destr(
        self,
        start: tuple[int, int],
        goal:  tuple[int, int],
    ) -> list[tuple[int, int]] | None:
        """A* where only confirmed structural walls block."""
        if start == goal:
            return [start]
        g = self.bsm.grid_size

        def h(a: tuple, b: tuple) -> int:
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        open_heap: list = [(h(start, goal), 0, start)]
        g_score: dict[tuple, int]            = {start: 0}
        came_from: dict[tuple, tuple | None] = {start: None}

        while open_heap:
            _, cost, cur = heapq.heappop(open_heap)
            if cur == goal:
                path: list[tuple] = []
                node: tuple | None = cur
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                return list(reversed(path))
            if cost > g_score.get(cur, 10**9):
                continue
            cx, cy = cur
            for d in range(4):
                nx, ny = cx + WALL_DX[d], cy + WALL_DY[d]
                if not (0 <= nx < g and 0 <= ny < g):
                    continue
                if (self.bsm.walls_known[cx, cy, d]
                        and self.bsm.walls_present[cx, cy, d]
                        and not self.bsm.walls_destr[cx, cy, d]):
                    continue
                nb = (nx, ny)
                new_cost = cost + 1
                if new_cost < g_score.get(nb, 10**9):
                    g_score[nb]   = new_cost
                    came_from[nb] = cur
                    heapq.heappush(
                        open_heap, (new_cost + h(nb, goal), new_cost, nb)
                    )
        return None

    def _nearest_base(self, agent_pos: tuple[int, int]) -> tuple[int, int]:
        dists = self.bsm.bfs_distances(agent_pos)
        best: tuple[int, int] = next(iter(self.known_enemy_bases))
        best_d = float("inf")
        for base in self.known_enemy_bases:
            d = dists.get(
                base, abs(base[0] - agent_pos[0]) + abs(base[1] - agent_pos[1])
            )
            if d < best_d:
                best_d, best = d, base
        return best

    # ─────────────────────────────────────────────────────────────────────────
    # Enemy base tracking
    # ─────────────────────────────────────────────────────────────────────────

    def _predict_enemy_bases(self, ally_base: tuple[int, int]) -> None:
        gs  = _GRID_SIZE
        cx  = (gs - 1) / 2.0
        cy  = (gs - 1) / 2.0
        r   = 0.38 * gs
        bx, by  = ally_base
        theta_0 = math.atan2(by - cy, bx - cx)
        for k in range(1, self.num_teams):
            theta = theta_0 + 2.0 * math.pi * k / self.num_teams
            px = int(round(cx + r * math.cos(theta)))
            py = int(round(cy + r * math.sin(theta)))
            px = max(0, min(gs - 1, px))
            py = max(0, min(gs - 1, py))
            pos = (px, py)
            self._predicted_bases.add(pos)
            self.known_enemy_bases.add(pos)

    def _sync_enemy_bases(self, obs: dict, step: int) -> None:
        bsm = self.bsm
        g   = bsm.grid_size
        seen_as_base: set[tuple[int, int]] = set()

        vc        = np.asarray(obs["agent_viewcone"], dtype=np.float32)
        from scripts.belief_state import CH_ENEMY_BASE
        H, W      = vc.shape[:2]
        ax        = int(obs["location"][0])
        ay        = int(obs["location"][1])
        direction = int(obs["direction"])
        wx_grid, wy_grid = _world_coords_for_viewcone(
            ax, ay, direction, H, W, bsm.vc_left, bsm.vc_behind,
        )
        for r, c in zip(*np.where(vc[:, :, CH_VISIBLE] > 0.5)):
            wx, wy = int(wx_grid[r, c]), int(wy_grid[r, c])
            if not (0 <= wx < g and 0 <= wy < g):
                continue
            if vc[r, c, CH_ENEMY_BASE] > 0.5:
                seen_as_base.add((wx, wy))
                self.known_enemy_bases.add((wx, wy))

        bvc = obs.get("base_viewcone")
        if bvc is not None and bsm.ally_base_pos is not None:
            bvc    = np.asarray(bvc, dtype=np.float32)
            BH, BW = bvc.shape[:2]
            radius = BH // 2
            bx, by = bsm.ally_base_pos
            for r in range(BH):
                for c in range(BW):
                    if bvc[r, c, CH_VISIBLE] < 0.5:
                        continue
                    wx = bx + (c - radius)
                    wy = by + (r - radius)
                    if not (0 <= wx < g and 0 <= wy < g):
                        continue
                    if bvc[r, c, CH_ENEMY_BASE] > 0.5:
                        seen_as_base.add((wx, wy))
                        self.known_enemy_bases.add((wx, wy))

        if not self._bases_predicted and bsm.ally_base_pos is not None:
            self._predict_enemy_bases(bsm.ally_base_pos)
            self._bases_predicted = True

        for base in list(self.known_enemy_bases):
            bx2, by2 = base
            if bsm.tile_seen_step[bx2, by2] == step and base not in seen_as_base:
                self.known_enemy_bases.discard(base)
                self._predicted_bases.discard(base)
                self._bases_maxed.discard(base)
                self._base_health.pop(base, None)
                if self._finish_locked_base == base:
                    self._finish_locked_base = None
                self._base_bombs_active = [
                    (b, exp) for b, exp in self._base_bombs_active if b != base
                ]

    # ─────────────────────────────────────────────────────────────────────────
    # Observation reconstruction (JSON lists → numpy arrays)
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _reconstruct(obs: dict) -> dict:
        out = {}
        for key, dtype in _OBS_DTYPES.items():
            val = obs.get(key)
            if val is None:
                continue
            if isinstance(val, (int, float)):
                out[key] = dtype(val)
            else:
                out[key] = np.array(val, dtype=dtype)
        return out
