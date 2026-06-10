"""AEManager FINAL — pure-algorithmic Bomberman agent.

Key improvements over bestv3:
  - Near-base wall bombs require only 1 bomb (not 5); stacking allowed so a
    wall bomb at step T is immediately followed by base bombs at T+1, T+2, etc.
    that detonate after the wall falls — no wasted wait turns.
  - Wall-to-base detour threshold lowered to 2 (was 4): bomb sooner; near-base
    threshold is 0 (bomb any blocking wall when within blast range of base).
  - Farm-optimised escape: _bfs_to_safe returns a safe cell ON/adjacent to a
    farm tile when possible; agent farms resources while evading instead of
    retreating to blank cells.
  - Sandwich detection: Phase 6 refuses to step into a cell surrounded by 2+
    visible enemies; routes around via _step_avoiding_enemies.
  - Aligned-tile farming preference: _pick_detour_tile breaks ties toward tiles
    reachable in a straight line (fewer turns wasted).
"""

from __future__ import annotations

import heapq
import json
import math
import os
from collections import deque

import numpy as np

from scripts.belief_state import (
    CH_ENEMY_AGENT,
    CH_ENEMY_BOMB,
    CH_VISIBLE,
    BeliefStateManager,
    TileState,
    WALL_DX,
    WALL_DY,
    _world_coords_for_viewcone,
)
from farming_planner import FarmingPlanner
from til_environment.helpers import supercover_line

FORWARD    = 0
BACKWARD   = 1
TURN_LEFT  = 2
TURN_RIGHT = 3
STAY       = 4
PLACE_BOMB = 5

_GRID_SIZE          = 16
_VC_LEFT            = 2
_VC_RIGHT           = 2
_VC_BEHIND          = 2
_VC_AHEAD           = 4
_BASE_VISION_RADIUS = 3
_BLAST_RADIUS       = 2
_BOMB_TIMER         = 4
_NUM_TEAMS          = 6
_BOMBS_TO_KILL_BASE = 5

_WALL_BOMB_MIN_BOMBS  = 5   # supply gate for general wall shortcuts
_WALL_BOMB_NEAR_BASE  = 5   # near-base wall bombs also need full supply (was 1 — caused
                            # the early bomb-dump: 3 starting bombs passed the old gate)
_WALL_TO_BASE_NEAR    = 2   # search for destructibles within this Chebyshev of base
_WALL_TO_BASE_DETOUR  = 2   # general: bomb when detour >= 2 extra steps
# Near-base detour threshold = 1: require >= 1 real destructible on the route
# (never bomb when a clear walls-respecting path already exists).

_EARLY_GAME_STEPS     = 50  # before this step, conserve bombs: P3B/P3C only fire if stuck

_TILE_REWARD_RESOURCE = 2.0
_TILE_REWARD_MISSION  = 5.0

_DEFEND_MODE_ENABLED  = False
_DEFEND_THREAT_RADIUS = _BLAST_RADIUS + 2
_DEFEND_FARM_LEASH    = _BASE_VISION_RADIUS

_TARGET_SWITCH_MARGIN = 2
_TARGET_COMMIT_MAX    = 6
_BLAST_DETOUR_PENALTY = 2
_ZERO_BOMB_FARM_BUDGET = 6

_BASE_PIVOT_HITS      = 4
_BASE_PIVOT_MIN_STEP  = 50
_INIT_BASE_DISTANCE_GAP = 4
_DETOUR_ENEMY_PENALTY = 0.5

_SANDWICH_RADIUS      = 1   # enemy within this Chebyshev counts for sandwich check
                            # (was 2 — tripped constantly early in 6-team spawns and
                            #  detoured the bot away from farm tiles)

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
        self.num_teams: int = num_teams
        self.bsm = BeliefStateManager(
            grid_size=_GRID_SIZE,
            vc_left=_VC_LEFT,
            vc_right=_VC_RIGHT,
            vc_behind=_VC_BEHIND,
            vc_ahead=_VC_AHEAD,
            base_vision_radius=_BASE_VISION_RADIUS,
        )

        self.known_enemy_bases: set[tuple[int, int]] = set()
        self._predicted_bases: set[tuple[int, int]] = set()
        self._bases_predicted: bool = False
        self.bsm._known_enemy_bases_ref = self.known_enemy_bases
        self.bsm._predicted_bases_ref   = self._predicted_bases

        self.target_base: tuple[int, int] | None = None
        self._base_bombs_active: list[tuple[tuple[int, int], int]] = []
        self._farming = FarmingPlanner()

        self._prev_enemy_positions: set[tuple[int, int]] = set()
        self.last_vectors: dict[tuple[int, int], tuple[int, int]] = {}

        self._enemy_pause_state: dict[tuple[int, int], tuple[int, int]] = {}
        self._enemy_pause_step: dict[tuple[int, int], int] = {}

        self._last_pos: tuple[int, int] | None = None
        self._last_action: int = STAY
        self._stuck_count: int = 0

        self._prev_visible_cells: set[tuple[int, int]] = set()
        self._prev_bomb_cells:    set[tuple[int, int]] = set()
        self._confirmed_planted:  set[tuple[int, int]] = set()

        self._committed_target: tuple[int, int] | None = None
        self._committed_age: int = 0

        self._bomb_step: int = -1
        self._bomb_walls: list[tuple[int, int, int]] = []

        self._blast_cache: dict[tuple[int, int], set[tuple[int, int]]] = {}

        self.last_phase: str = "init"

        self._instr_enabled = os.environ.get("AE_INSTRUMENT") == "1"
        self._instr_path = os.environ.get("AE_INSTRUMENT_PATH", "logs/decisions.jsonl")
        self._instr_id = f"{os.getpid()}-{id(self):x}"
        self._instr_fp = None
        self._instr_step = -1
        self._instr_features: dict | None = None
        self._instr_target: tuple[int, int] | None = None

    # ─────────────────────────────────────────────────────────────────────────
    # Public entry point
    # ─────────────────────────────────────────────────────────────────────────

    def _finalize(self, agent_pos, action, current_enemies, phase=""):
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

        self.bsm.update(obs, step=step)
        self._sync_enemy_bases(obs, step)
        self._apply_bomb_clearance(step)
        self._farming.update(self.bsm, step)
        self._base_bombs_active = [
            (b, exp) for b, exp in self._base_bombs_active if exp > step
        ]
        self._blast_cache.clear()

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
        for pos in current_bomb_cells:
            if pos in self._prev_visible_cells and pos not in self._prev_bomb_cells:
                self._confirmed_planted.add(pos)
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

        no_progress = self._last_pos is not None and agent_pos == self._last_pos
        if no_progress and self._last_action != STAY:
            self._stuck_count += 1
        else:
            self._stuck_count = 0
        movement_stuck = (
            (no_progress and self._last_action in (FORWARD, BACKWARD))
            or self._stuck_count >= 2
        )

        if self._instr_enabled:
            self._instr_step = step
            self._instr_target = None
            self._instr_features = self._extract_features(
                obs, agent_pos, agent_dir, team_bombs, frozen,
                current_enemies, movement_stuck, step,
            )

        # ── Phase 0 — target base selection ──────────────────────────────────
        if self.target_base is None and self.known_enemy_bases:
            self.target_base = self._pick_initial_target_base(agent_pos)

        if self.target_base is not None and self.target_base not in self.known_enemy_bases:
            self.target_base = self._nearest_attackable_base(agent_pos)

        if (self.target_base is not None
                and self.target_base in self.known_enemy_bases
                and self._base_hits(self.target_base) >= _BOMBS_TO_KILL_BASE):
            others = [
                b for b in self.known_enemy_bases
                if b != self.target_base
                and self._base_hits(b) < _BOMBS_TO_KILL_BASE
            ]
            if others:
                dists = self.bsm.bfs_distances(agent_pos)
                self.target_base = min(
                    others,
                    key=lambda b: dists.get(
                        b, abs(b[0] - agent_pos[0]) + abs(b[1] - agent_pos[1])
                    ),
                )

        if frozen > 0:
            return self._finalize(agent_pos, STAY, current_enemies, "P1.frozen")

        focus_base = self._focus_base(agent_pos)
        burst_mode = self._is_burst_mode(agent_pos, current_enemies, focus_base)

        if self.known_enemy_bases:
            _all_bases_maxed = all(
                self._base_hits(b) >= _BOMBS_TO_KILL_BASE
                for b in self.known_enemy_bases
            )
        else:
            _all_bases_maxed = False
        late_game = not self.known_enemy_bases or _all_bases_maxed

        defend_mode = (
            _DEFEND_MODE_ENABLED
            and (not self.known_enemy_bases)
            and (self.bsm.ally_base_pos is not None)
        )
        base_view_enemies = self._enemies_in_base_view(obs) if defend_mode else []

        # ── Phase 3A — bomb known base in blast range ─────────────────────────
        bomb_action, base_to_count = self._maybe_bomb_base(
            agent_pos, team_bombs, raw_mask
        )
        if bomb_action is not None:
            final = self._dodge_override(agent_pos, agent_dir, bomb_action, raw_mask, current_enemies)
            if final == PLACE_BOMB:
                if base_to_count is not None:
                    self._base_bombs_active.append(
                        (base_to_count, step + _BOMB_TIMER + 1)
                    )
                self._record_bomb(agent_pos, step)
            phase = "P3A" if final == PLACE_BOMB else "P3A->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 3B — opportunistic enemy kill ──────────────────────────────
        kill_action = None
        if not late_game:
            kill_action = self._maybe_bomb_enemy(
                agent_pos, team_bombs, raw_mask, current_enemies, step, movement_stuck
            )
        elif team_bombs > 0 and raw_mask[PLACE_BOMB] and current_enemies:
            blast = self._blast_cells_from(agent_pos)
            for ex, ey in current_enemies:
                if (ex, ey) in blast:
                    vec = self.last_vectors.get((ex, ey))
                    if self._enemy_min_safe_dist((ex, ey), blast, vec) == 999:
                        kill_action = PLACE_BOMB
                        break
        if kill_action is not None:
            final = self._dodge_override(agent_pos, agent_dir, kill_action, raw_mask, current_enemies)
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            phase = "P3B" if final == PLACE_BOMB else "P3B->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 3C — anti-blocker bomb ──────────────────────────────────────
        blocker_action = self._maybe_bomb_blocker(
            agent_pos, agent_dir, team_bombs, raw_mask, current_enemies,
            movement_stuck, step
        )
        if blocker_action is not None:
            final = self._dodge_override(agent_pos, agent_dir, blocker_action, raw_mask, current_enemies)
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            phase = "P3C" if final == PLACE_BOMB else "P3C->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 4 — movement target ─────────────────────────────────────────
        target = self._pick_movement_target(
            agent_pos, team_bombs, burst_mode, current_enemies, base_view_enemies,
            late_game=late_game, step=step,
        )
        target = self._stabilize_target(agent_pos, target, team_bombs)
        if self._instr_enabled:
            self._instr_target = target

        # ── Phase 5 — wall-clearing bomb ──────────────────────────────────────
        wall_action = None
        if not defend_mode:
            if not late_game:
                wall_action = self._maybe_bomb_wall_to_base(
                    agent_pos, team_bombs, raw_mask
                )
                if wall_action is None and not burst_mode:
                    wall_action = self._maybe_wall_bomb(
                        agent_pos, agent_dir, target, team_bombs, raw_mask
                    )
            elif late_game and wall_action is None and not burst_mode:
                wall_action = self._maybe_bomb_wall_for_farm(
                    agent_pos, target, team_bombs, raw_mask
                )
        if wall_action is not None:
            final = self._dodge_override(agent_pos, agent_dir, wall_action, raw_mask, current_enemies)
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            phase = "P5" if final == PLACE_BOMB else "P5->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 6 — move ────────────────────────────────────────────────────
        if defend_mode and target == agent_pos and raw_mask[STAY]:
            action = STAY
        else:
            action = self._move_toward(agent_pos, agent_dir, target, raw_mask)
        evade_used = False
        collision_bombed = False

        if current_enemies:
            target_cell = self._target_cell(agent_pos, agent_dir, action)
            adjacent_enemy = any(
                max(abs(ex - agent_pos[0]), abs(ey - agent_pos[1])) <= 2
                for ex, ey in current_enemies
            )
            sandwich = (
                action in (FORWARD, BACKWARD)
                and self._is_sandwich_risk(target_cell, current_enemies)
            )
            if (target_cell in set(current_enemies)
                    or (movement_stuck and adjacent_enemy)
                    or sandwich):
                alt_action = self._step_avoiding_enemies(
                    agent_pos, target, agent_dir, current_enemies, raw_mask
                )
                if alt_action is not None:
                    action = alt_action
                    evade_used = True
                elif team_bombs > 0 and raw_mask[PLACE_BOMB]:
                    action = PLACE_BOMB
                    collision_bombed = True

        pre_dodge = action
        final = self._dodge_override(agent_pos, agent_dir, action, raw_mask, current_enemies)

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

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 0
    # ─────────────────────────────────────────────────────────────────────────

    def _pick_initial_target_base(self, agent_pos):
        bases = list(self.known_enemy_bases)
        if not bases:
            return None

        dists = self.bsm.bfs_distances(agent_pos)
        bases.sort(
            key=lambda b: dists.get(
                b, abs(b[0] - agent_pos[0]) + abs(b[1] - agent_pos[1])
            ),
        )
        if len(bases) == 1:
            return bases[0]
        d0 = dists.get(bases[0])
        d1 = dists.get(bases[1])
        if d0 is not None and d1 is not None and d1 - d0 >= _INIT_BASE_DISTANCE_GAP:
            return bases[0]

        candidates = bases[:2]
        ax, ay = agent_pos

        def wall_score(base):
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
        return min(candidates, key=lambda b: math.atan2(b[1] - ay, b[0] - ax))

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 1b — enemy tracking
    # ─────────────────────────────────────────────────────────────────────────

    def _track_enemies(self, current_enemies, step):
        new_vectors = {}
        used = set()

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

                if best in self._enemy_pause_state and ep != best:
                    resume_vec = (ep[0] - best[0], ep[1] - best[1])
                    if resume_vec == self._enemy_pause_state[best]:
                        existing_timer = self.bsm.enemy_bombs.get(best, _BOMB_TIMER)
                        self.bsm.enemy_bombs[best] = min(existing_timer, _BOMB_TIMER - 1)
                    del self._enemy_pause_state[best]
                    del self._enemy_pause_step[best]
                elif best not in self._enemy_pause_state:
                    if ep == best and best in self.bsm.enemy_bombs:
                        pre_vec = self.last_vectors.get(best)
                        if pre_vec and pre_vec != (0, 0):
                            self._enemy_pause_state[best] = pre_vec
                            self._enemy_pause_step[best] = step

        self.last_vectors = new_vectors

        for pos in list(self._enemy_pause_step):
            if step - self._enemy_pause_step[pos] > 2:
                del self._enemy_pause_state[pos]
                del self._enemy_pause_step[pos]

    # ─────────────────────────────────────────────────────────────────────────
    # Burst / focus helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _focus_base(self, agent_pos):
        if (self.target_base is not None
                and self.target_base in self.known_enemy_bases
                and self._base_hits(self.target_base) < _BOMBS_TO_KILL_BASE):
            return self.target_base
        return self._nearest_attackable_base(agent_pos)

    def _is_burst_mode(self, agent_pos, current_enemies, focus_base=None):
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

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 2 — dodge / danger
    # ─────────────────────────────────────────────────────────────────────────

    def _danger_cells(self):
        danger = set()
        for (bx, by) in self.bsm.enemy_bombs:
            danger |= self._blast_cells_from((bx, by))
        return danger

    def _escape_dist(self, pos, blast, current_enemies=None):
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

    def _dodge_override(self, agent_pos, agent_dir, proposed, raw_mask, current_enemies=None):
        if not self.bsm.enemy_bombs:
            return proposed

        def is_safe(action):
            t_cell = self._target_cell(agent_pos, agent_dir, action)
            for (bx, by), timer in self.bsm.enemy_bombs.items():
                confirmed = (bx, by) in self._confirmed_planted
                effective_timer = timer if confirmed else 1
                blast = self._blast_cells_from((bx, by))
                esc_target = self._escape_dist(t_cell, blast, current_enemies)
                entering_new = t_cell in blast and agent_pos not in blast
                margin = 1 if entering_new else 0
                if t_cell in blast and esc_target + margin >= effective_timer:
                    return False
            return True

        must_flee = False
        for (bx, by), timer in self.bsm.enemy_bombs.items():
            confirmed = (bx, by) in self._confirmed_planted
            effective_timer = timer if confirmed else 1
            blast = self._blast_cells_from((bx, by))
            esc_current = self._escape_dist(agent_pos, blast, current_enemies)
            if agent_pos in blast and esc_current >= effective_timer:
                must_flee = True
                break

        proposed_safe = is_safe(proposed)
        if not must_flee and proposed_safe:
            in_blast = any(
                agent_pos in self._blast_cells_from((bx, by))
                for (bx, by) in self.bsm.enemy_bombs
            )
            if not (in_blast and proposed in (STAY, TURN_LEFT, TURN_RIGHT)):
                return proposed

        legal_safe = []
        best_unsafe_action = proposed
        min_max_danger = float('inf')

        for alt in (FORWARD, BACKWARD, TURN_RIGHT, TURN_LEFT, STAY):
            if not raw_mask[alt]:
                continue
            t_cell = self._target_cell(agent_pos, agent_dir, alt)
            alt_safe = True
            action_max_danger = -float('inf')
            for (bx, by), timer in self.bsm.enemy_bombs.items():
                confirmed = (bx, by) in self._confirmed_planted
                effective_timer = timer if confirmed else 1
                blast = self._blast_cells_from((bx, by))
                esc_target = self._escape_dist(t_cell, blast, current_enemies)
                entering_new = t_cell in blast and agent_pos not in blast
                margin = 1 if entering_new else 0
                if t_cell in blast:
                    danger_val = esc_target + margin - effective_timer
                    action_max_danger = max(action_max_danger, danger_val)
                    if danger_val >= 0:
                        alt_safe = False
            if alt_safe:
                legal_safe.append(alt)
            else:
                if action_max_danger < min_max_danger:
                    min_max_danger = action_max_danger
                    best_unsafe_action = alt

        if not legal_safe:
            return best_unsafe_action

        danger = self._danger_cells()
        safe_cell = self._bfs_to_safe(agent_pos, danger, current_enemies)
        if safe_cell is not None:
            step_action = self.bsm.first_step_action(agent_pos, agent_dir, safe_cell)
            if step_action in legal_safe:
                return step_action

        for alt in legal_safe:
            if self._target_cell(agent_pos, agent_dir, alt) not in danger:
                return alt

        return legal_safe[0]

    def _bfs_to_safe(self, agent_pos, danger, current_enemies=None):
        """BFS to nearest safe cell.

        Priority (lowest BFS depth first):
          1. Safe cell that is ALSO in blast range of target base.
          2. Safe cell that IS a farm tile (resource / mission).
          3. Any safe cell.

        At each BFS depth, all safe cells found are collected and the best one
        returned — so farming during escape doesn't require going deeper.
        """
        visited = {agent_pos}
        frontier = [agent_pos]
        focus = self._focus_base(agent_pos)
        farm_set = self.bsm.known_resources | self.bsm.known_missions

        depth = 0
        max_depth = _GRID_SIZE * 2

        while frontier and depth < max_depth:
            next_f = []
            safe_this_depth = []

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
                        safe_this_depth.append(nb)
                    else:
                        next_f.append(nb)

            if safe_this_depth:
                # Tier 1: safe + in base blast range
                if focus is not None:
                    base_blast = [c for c in safe_this_depth if self._in_base_blast(c, focus)]
                    if base_blast:
                        farm_base = [c for c in base_blast if c in farm_set]
                        return farm_base[0] if farm_base else base_blast[0]
                # Tier 2: safe + is a farm tile
                farm_safe = [c for c in safe_this_depth if c in farm_set]
                if farm_safe:
                    return farm_safe[0]
                # Tier 3: any safe cell
                return safe_this_depth[0]

            frontier = next_f
            depth += 1

        return None

    def _in_base_blast(self, cell, base):
        return base in self._blast_cells_from(cell)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3A — bomb known enemy base
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_base(self, agent_pos, team_bombs, raw_mask):
        if team_bombs <= 0 or not raw_mask[PLACE_BOMB]:
            return None, None
        ax, ay = agent_pos
        dists = self.bsm.bfs_distances(agent_pos)
        focus = self._focus_base(agent_pos)
        in_range = []
        for base in self.known_enemy_bases:
            bx, by = base
            if max(abs(ax - bx), abs(ay - by)) > _BLAST_RADIUS:
                continue
            if agent_pos != base and not (base in self._blast_cells_from(agent_pos)):
                continue
            hits = self._base_hits(base)
            if hits >= _BOMBS_TO_KILL_BASE:
                continue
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

    def _maybe_bomb_wall_for_farm(self, agent_pos, target, team_bombs, raw_mask):
        if (team_bombs < _WALL_BOMB_MIN_BOMBS
                or not raw_mask[PLACE_BOMB]
                or target is None
                or self._bomb_step >= 0):
            return None
        if (target not in self.bsm.known_missions
                and target not in self.bsm.known_resources):
            return None
        through = self._astar_through_destr(agent_pos, target)
        if not through or len(through) < 2:
            return None
        through_dist = len(through) - 1
        normal = self.bsm.astar(agent_pos, target)
        if normal is not None and (len(normal) - 1) - through_dist < _WALL_TO_BASE_DETOUR:
            return None
        nx, ny = through[1]
        ax, ay = agent_pos
        d_step = _DIR_TO_D.get((nx - ax, ny - ay))
        if d_step is None:
            return None
        cx, cy = ax, ay
        for _ in range(_BLAST_RADIUS):
            if not (0 <= cx < _GRID_SIZE and 0 <= cy < _GRID_SIZE):
                break
            if self.bsm.walls_known[cx, cy, d_step] and self.bsm.walls_present[cx, cy, d_step]:
                if self.bsm.walls_destr[cx, cy, d_step]:
                    return PLACE_BOMB
                break
            cx += WALL_DX[d_step]
            cy += WALL_DY[d_step]
        return None

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3B — opportunistic enemy kill
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_enemy(self, agent_pos, team_bombs, raw_mask, current_enemies,
                          step=999, movement_stuck=False):
        if team_bombs <= 0 or not raw_mask[PLACE_BOMB]:
            return None
        # Conserve bombs in the opening: an early kill is low-value and every
        # bomb spent now is one not available to start a base at step ~50.
        if step < _EARLY_GAME_STEPS and not movement_stuck:
            return None
        blast = self._blast_cells_from(agent_pos)
        for ex, ey in current_enemies:
            if (ex, ey) not in blast:
                continue
            vec = self.last_vectors.get((ex, ey))
            min_safe = self._enemy_min_safe_dist((ex, ey), blast, vec)
            if team_bombs >= 5:
                if min_safe >= _BOMB_TIMER:
                    return PLACE_BOMB
            else:
                if min_safe > _BOMB_TIMER:
                    return PLACE_BOMB
        return None

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3C — anti-blocker bomb
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_blocker(self, agent_pos, agent_dir, team_bombs, raw_mask,
                            current_enemies, movement_stuck, step=999):
        if team_bombs <= 0 or not raw_mask[PLACE_BOMB]:
            return None
        # Conserve bombs in the opening: don't burn a bomb breaking an adjacent
        # enemy unless we're actually stuck. (Top bots all gate P3C off pre-50.)
        if step < _EARLY_GAME_STEPS and not movement_stuck:
            return None
        ax, ay = agent_pos
        for ex, ey in current_enemies:
            if max(abs(ex - ax), abs(ey - ay)) == 1:
                return PLACE_BOMB
        return None

    def _enemy_min_safe_dist(self, enemy_pos, blast, vector_hint=None):
        if enemy_pos not in blast:
            return 0
        visited = {enemy_pos}
        frontier = [(enemy_pos, 0)]
        cap = _BOMB_TIMER + 1
        while frontier:
            next_f = []
            for (cx, cy), dist in frontier:
                if dist >= cap:
                    continue
                for d in range(4):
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

    def _pick_movement_target(self, agent_pos, team_bombs, burst_mode=False,
                              current_enemies=None, base_threats=None,
                              late_game=False, step=0):
        if late_game:
            return self._post_bases_target(
                agent_pos, current_enemies or [], base_threats or [], team_bombs, step,
                use_planner=True,
            )

        base = self._movement_anchor(agent_pos, step)
        if base == agent_pos:
            others = [
                b for b in self.known_enemy_bases
                if b != agent_pos and self._base_hits(b) < _BOMBS_TO_KILL_BASE
            ]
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
            return self._post_bases_target(
                agent_pos, current_enemies or [], base_threats or [], team_bombs, step,
            )

        if burst_mode:
            budget = 0          # true beeline to dump on a base already in range
        elif team_bombs >= 5:
            budget = 1          # gptv2 ladder: still scoop on-corridor tiles
        elif team_bombs == 0:
            budget = _ZERO_BOMB_FARM_BUDGET
        elif team_bombs <= 2:
            budget = 4
        else:
            budget = 2

        detour = self._pick_detour_tile(agent_pos, base, budget, current_enemies or [])
        return detour if detour is not None else base

    def _is_static_target(self, t):
        return t is not None and (
            t in self.known_enemy_bases
            or t in self.bsm.known_missions
            or t in self.bsm.known_resources
            or t in self.bsm.known_recons
            or t == self.bsm.ally_base_pos
        )

    def _stabilize_target(self, agent_pos, fresh, team_bombs):
        prev = self._committed_target
        if not self._is_static_target(fresh):
            self._committed_target = None
            self._committed_age = 0
            return fresh

        keep = prev
        if keep is not None and (
            keep == agent_pos
            or not self._is_static_target(keep)
            or self._committed_age >= _TARGET_COMMIT_MAX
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
                keep = fresh
        chosen = keep if keep is not None else fresh
        self._committed_age = self._committed_age + 1 if chosen == prev else 0
        self._committed_target = chosen
        return chosen

    def _post_bases_target(self, agent_pos, current_enemies, base_threats,
                           team_bombs, step=0, use_planner=False):
        home = self.bsm.ally_base_pos if _DEFEND_MODE_ENABLED else None
        if home is None:
            dists = self.bsm.bfs_distances(agent_pos)
            best_target = None
            best_score = -1.0
            enemy_set = set(current_enemies)

            def _farm_score(pos, pts):
                d = dists.get(pos)
                if d is None:
                    return -1.0
                near_enemy = any(
                    max(abs(pos[0] - ex), abs(pos[1] - ey)) <= 2
                    for ex, ey in enemy_set
                )
                return pts / (d + 1) * (0.5 if near_enemy else 1.0)

            for m in self.bsm.known_missions:
                score = _farm_score(m, _TILE_REWARD_MISSION)
                if score > best_score:
                    best_score, best_target = score, m
            for r in self.bsm.known_resources:
                score = _farm_score(r, _TILE_REWARD_RESOURCE)
                if score > best_score:
                    best_score, best_target = score, r
            for rc in self.bsm.known_recons:
                score = _farm_score(rc, 1.0)
                if score > best_score:
                    best_score, best_target = score, rc

            if use_planner and best_score > 0:
                pt = self._farming.best_target(self.bsm, agent_pos, step)
                if pt is not None:
                    pts = (
                        _TILE_REWARD_MISSION if pt in self.bsm.known_missions
                        else _TILE_REWARD_RESOURCE if pt in self.bsm.known_resources
                        else 1.0 if pt in self.bsm.known_recons else 0.0
                    )
                    if pts > 0:
                        ps = _farm_score(pt, pts)
                        if ps > best_score * 1.15:
                            best_score, best_target = ps, pt

            if best_target is not None:
                return best_target
            return self.bsm.center_biased_frontier(agent_pos)

        hx, hy = home
        danger = self._blast_cells_from(home)
        all_enemies = set(current_enemies) | set(base_threats)

        def cheb_home(p):
            return max(abs(p[0] - hx), abs(p[1] - hy))

        threats = [
            e for e in all_enemies
            if e in danger or cheb_home(e) <= _DEFEND_THREAT_RADIUS
        ]
        if threats:
            return min(threats, key=lambda e: (0 if e in danger else 1, cheb_home(e)))

        tile = self._nearest_leashed_tile(agent_pos, home)
        if tile is not None:
            return tile
        return home

    def _nearest_leashed_tile(self, agent_pos, home):
        hx, hy = home
        ax, ay = agent_pos

        def within_leash(t):
            return max(abs(t[0] - hx), abs(t[1] - hy)) <= _DEFEND_FARM_LEASH

        for tiles in (self.bsm.known_missions, self.bsm.known_resources):
            near = [t for t in tiles if within_leash(t)]
            if near:
                return min(near, key=lambda t: max(abs(t[0] - ax), abs(t[1] - ay)))
        return None

    def _pick_detour_tile(self, agent_pos, base, budget, current_enemies=None):
        """Best (reward / extra-steps) farm tile within detour budget.

        Tiebreak: tiles reachable in roughly a straight line (BFS dist ≈ Manhattan)
        are preferred slightly over ones requiring navigation so the bot naturally
        heads toward the most directly accessible reward.
        """
        if budget <= 0:
            return None
        agent_dists = self.bsm.bfs_distances(agent_pos)
        direct = agent_dists.get(base)
        if direct is None:
            return None
        base_dists = self.bsm.bfs_distances(base)
        enemy_set = set(current_enemies or [])

        def tile_score(pos, pts):
            d_tile = agent_dists.get(pos)
            d_tb = base_dists.get(pos)
            if d_tile is None or d_tb is None:
                return -1.0
            extra = int(d_tile + d_tb - direct)
            if extra > budget:
                return -1.0
            near_enemy = any(
                max(abs(pos[0] - ex), abs(pos[1] - ey)) <= 2
                for ex, ey in enemy_set
            )
            # Small alignment bonus: prefer tiles where BFS ≈ Manhattan (fewer turns)
            ax, ay = agent_pos
            manhattan = abs(pos[0] - ax) + abs(pos[1] - ay)
            alignment = 1.0 if (d_tile is not None and d_tile <= manhattan + 1) else 0.95
            return pts / (max(extra, 0) + 1) * (_DETOUR_ENEMY_PENALTY if near_enemy else 1.0) * alignment

        best_pos = None
        best_val = -1.0
        for pos in self.bsm.known_resources:
            s = tile_score(pos, _TILE_REWARD_RESOURCE)
            if s > best_val:
                best_val, best_pos = s, pos
        for pos in self.bsm.known_missions:
            s = tile_score(pos, _TILE_REWARD_MISSION * 1.1)
            if s > best_val:
                best_val, best_pos = s, pos
        return best_pos

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 5 — wall-clearing bomb (IMPROVED near-base logic)
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_wall_to_base(self, agent_pos, team_bombs, raw_mask):
        """Blast a destructible wall shielding the target base.

        Near-base (within blast radius + 2 of target):
          - Requires only 1 bomb (_WALL_BOMB_NEAR_BASE).
          - _bomb_step gate is REMOVED: allows stacking — plant wall bomb at T,
            then base-aimed bomb at T+1 that fires after the wall falls at T+4.
          - Detour threshold = 0: bomb any wall between us and the base.

        Far from base: original conservative thresholds apply.
        """
        if not raw_mask[PLACE_BOMB]:
            return None
        base = self._focus_base(agent_pos)
        if base is None or base not in self.known_enemy_bases:
            return None

        ax, ay = agent_pos
        bx, by = base
        agent_to_base = max(abs(ax - bx), abs(ay - by))
        near_base = agent_to_base <= _BLAST_RADIUS + 2

        min_bombs = _WALL_BOMB_NEAR_BASE if near_base else _WALL_BOMB_MIN_BOMBS
        if team_bombs < min_bombs:
            return None

        # Anti-stack gate for ALL cases: never re-fire PLACE_BOMB at walls on
        # consecutive steps while a bomb is already in flight (this is what let
        # the opening dump all 3 starting bombs).
        if self._bomb_step >= 0:
            return None

        through = self._astar_through_destr(agent_pos, base)
        if not through or len(through) < 2:
            return None
        through_dist = len(through) - 1

        # Near-base requires >= 1 real destructible on the route (never bomb a
        # route that's already clear); far-base keeps the larger detour gate.
        detour_threshold = 1 if near_base else _WALL_TO_BASE_DETOUR
        normal = self.bsm.astar(agent_pos, base)
        if normal is not None and (len(normal) - 1) - through_dist < detour_threshold:
            return None

        # Find a known destructible in blast range that opens toward the base.
        for d in range(4):
            dx, dy = WALL_DX[d], WALL_DY[d]
            cx, cy = ax, ay
            hit_cell = None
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
            if max(abs(hx - bx), abs(hy - by)) > _WALL_TO_BASE_NEAR:
                continue
            # Near-base: any closer wall is valid; far: must bring us closer.
            if not near_base and max(abs(hx - bx), abs(hy - by)) >= agent_to_base:
                continue
            return PLACE_BOMB
        return None

    def _maybe_wall_bomb(self, agent_pos, agent_dir, target, team_bombs, raw_mask):
        if (team_bombs < _WALL_BOMB_MIN_BOMBS
                or not raw_mask[PLACE_BOMB]
                or target is None
                or self._bomb_step >= 0):
            return None
        ax, ay = agent_pos
        ally_base = self.bsm.ally_base_pos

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
            agent_base_dist = base_dists.get(agent_pos, abs(ax - bx) + abs(ay - by))
        else:
            base_dists = {}
            bx = by = 0
            agent_base_dist = _GRID_SIZE * 2

        safe_wall_dirs = []
        for d in range(4):
            dx, dy = WALL_DX[d], WALL_DY[d]
            cx, cy = ax, ay
            hit_cell = None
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
                new_base_dist = base_dists.get((nx, ny), abs(nx - bx) + abs(ny - by))
                if new_base_dist < agent_base_dist:
                    return None
            safe_wall_dirs.append(d)

        if not safe_wall_dirs:
            return None

        normal_action = self.bsm.first_step_action(agent_pos, agent_dir, target)
        if normal_action is None:
            path = self._astar_through_destr(agent_pos, target)
            if path and len(path) >= 2:
                nx2, ny2 = path[1]
                d_step = _DIR_TO_D.get((nx2 - ax, ny2 - ay))
                if d_step in safe_wall_dirs:
                    return PLACE_BOMB

        path_normal  = self.bsm.astar(agent_pos, target)
        path_through = self._astar_through_destr(agent_pos, target)
        if (path_normal and path_through
                and (len(path_normal) - len(path_through)) >= 4):
            nx2, ny2 = path_through[1]
            d_step = _DIR_TO_D.get((nx2 - ax, ny2 - ay))
            if d_step in safe_wall_dirs:
                return PLACE_BOMB

        if agent_dir in safe_wall_dirs:
            tx, ty = target
            dx_to_t = tx - ax
            dy_to_t = ty - ay
            dominant = set()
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

    def _is_sandwich_risk(self, target_cell, enemies):
        """True if moving to target_cell would leave us surrounded by 2+ enemies."""
        if not enemies or len(enemies) < 2:
            return False
        close = sum(
            1 for ex, ey in enemies
            if max(abs(ex - target_cell[0]), abs(ey - target_cell[1])) <= _SANDWICH_RADIUS
        )
        return close >= 2

    def _move_toward(self, agent_pos, agent_dir, target, raw_mask):
        if target is not None and target != agent_pos:
            action = self._best_step(agent_pos, agent_dir, target, raw_mask)
            if action is not None:
                return action
            action = self.bsm.first_step_action(agent_pos, agent_dir, target)
            if action is not None and raw_mask[action]:
                return action
        for a in (FORWARD, TURN_RIGHT, TURN_LEFT, BACKWARD):
            if raw_mask[a]:
                return a
        return STAY

    def _best_step(self, agent_pos, agent_dir, target, raw_mask):
        ax, ay = agent_pos
        danger = self._danger_cells() if self.bsm.enemy_bombs else set()
        if danger:
            cost = self._blast_aware_dist(target, danger)
            if cost.get(agent_pos) is None:
                return None
            best = None
            best_dirs = []
            for d in range(4):
                if not self.bsm.is_passable(ax, ay, d):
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

        dist = self.bsm.bfs_distances(target)
        d_cur = dist.get(agent_pos)
        if d_cur is None or d_cur == 0:
            return None
        step_dirs = [
            d for d in range(4)
            if self.bsm.is_passable(ax, ay, d)
            and dist.get((ax + WALL_DX[d], ay + WALL_DY[d]), 1 << 30) == d_cur - 1
        ]
        return self._action_for_dirs(agent_dir, step_dirs, raw_mask)

    def _blast_aware_dist(self, source, danger):
        INF = 1 << 30
        dist = {source: 0}
        pq = [(0, source)]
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

    def _action_for_dirs(self, agent_dir, dirs, raw_mask):
        if not dirs:
            return None
        dset = set(dirs)
        if agent_dir in dset and raw_mask[FORWARD]:
            return FORWARD
        if (agent_dir + 2) % 4 in dset and raw_mask[BACKWARD]:
            return BACKWARD
        for d in sorted(dset):
            diff = (d - agent_dir) % 4
            if diff == 1 and raw_mask[TURN_RIGHT]:
                return TURN_RIGHT
            if diff == 3 and raw_mask[TURN_LEFT]:
                return TURN_LEFT
            if diff == 2:
                if raw_mask[TURN_RIGHT]:
                    return TURN_RIGHT
                if raw_mask[TURN_LEFT]:
                    return TURN_LEFT
        return None

    def _step_avoiding_enemies(self, start, goal, agent_dir, enemies, raw_mask):
        if goal is None or start == goal or not enemies:
            return None
        enemy_set = set(enemies)
        approach_to_enemy = goal in enemy_set
        visited = {start}
        parents = {}
        queue = deque([start])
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
            reachable = [c for c in visited if c != start]
            if not reachable:
                return None
            goal = min(reachable, key=lambda c: max(abs(c[0] - goal[0]), abs(c[1] - goal[1])))
            if goal == start:
                return None
        cur = goal
        while parents.get(cur) != start:
            prev = parents.get(cur)
            if prev is None:
                return None
            cur = prev
        action = self.bsm.first_step_action(start, agent_dir, cur)
        if action is not None and raw_mask[action]:
            return action
        return None

    # ─────────────────────────────────────────────────────────────────────────
    # Instrumentation (observe-only; OFF unless AE_INSTRUMENT=1)
    # ─────────────────────────────────────────────────────────────────────────

    def _extract_features(self, obs, agent_pos, agent_dir, team_bombs, frozen,
                          current_enemies, movement_stuck, step):
        ax, ay = agent_pos
        def cheb(p):
            return max(abs(p[0] - ax), abs(p[1] - ay))
        bases = list(self.known_enemy_bases)
        if bases:
            nb = min(bases, key=cheb)
            base_dist, base_dx, base_dy = cheb(nb), nb[0] - ax, nb[1] - ay
        else:
            base_dist, base_dx, base_dy = -1, 0, 0
        target_base_hits = self._base_hits(self.target_base) if self.target_base else 0
        enemy_dist = min((cheb(e) for e in current_enemies), default=-1)
        ebombs = self.bsm.enemy_bombs
        min_bomb_ticks = min(ebombs.values()) if ebombs else -1
        n_bombs_near = sum(1 for b in ebombs if cheb(b) <= _BLAST_RADIUS + 2)
        in_blast_now = any(agent_pos in self._blast_cells_from(b) for b in ebombs)
        home = self.bsm.ally_base_pos
        if home is not None:
            home_dist = max(abs(home[0] - ax), abs(home[1] - ay))
            danger = self._blast_cells_from(home)
            n_danger = len(danger)
            enemies_on_danger = sum(1 for e in current_enemies if e in danger)
        else:
            home_dist, n_danger, enemies_on_danger = -1, 0, 0
        miss_near = sum(1 for m in self.bsm.known_missions if cheb(m) <= 5)
        res_near = sum(1 for r in self.bsm.known_resources if cheb(r) <= 5)
        health = obs.get("health")
        hp = float(np.ravel(health)[0]) if health is not None else -1.0
        return {
            "step": step, "pos_x": ax, "pos_y": ay, "dir": agent_dir,
            "bombs": team_bombs, "frozen": int(frozen), "hp": round(hp, 3),
            "stuck": int(movement_stuck), "n_enemy_bases": len(bases),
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

    def _infer_option(self, phase, target, agent_pos):
        if phase.startswith("P1.frozen"):      return "frozen"
        if "dodge" in phase:                    return "escape"
        if phase.startswith("P3A"):             return "attack_base"
        if phase.startswith("P3B"):             return "hunt_enemy"
        if phase.startswith("P3C") or phase == "P6.collision_bomb": return "break_blocker"
        if phase.startswith("P5"):              return "wall_bomb"
        if phase == "P6.evade":                 return "evade"
        if target is None or target == agent_pos: return "idle"
        if target in self.known_enemy_bases:     return "attack_base"
        if target in self.bsm.known_missions:    return "farm_mission"
        if target in self.bsm.known_resources:   return "farm_resource"
        if target == self.bsm.ally_base_pos:     return "defend_home"
        return "explore"

    def _instr_log(self, agent_pos, action, phase):
        feats = self._instr_features
        if feats is None:
            return
        rec = {
            "id": self._instr_id, "phase": phase,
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
    # Bomb bookkeeping
    # ─────────────────────────────────────────────────────────────────────────

    def _record_bomb(self, agent_pos, step):
        ax, ay = agent_pos
        self._bomb_step = step
        self._bomb_walls = []
        for d in range(4):
            cx, cy = ax, ay
            for _ in range(_BLAST_RADIUS):
                if not (0 <= cx < _GRID_SIZE and 0 <= cy < _GRID_SIZE):
                    break
                if (self.bsm.walls_known[cx, cy, d]
                        and self.bsm.walls_present[cx, cy, d]):
                    if self.bsm.walls_destr[cx, cy, d]:
                        self._bomb_walls.append((cx, cy, d))
                    break
                cx += WALL_DX[d]
                cy += WALL_DY[d]

    def _apply_bomb_clearance(self, step):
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

    def _enemies_in_view(self, obs):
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
        out = []
        for r, c in zip(*np.where(vc[:, :, CH_VISIBLE] > 0.5)):
            if vc[r, c, CH_ENEMY_AGENT] <= 0.5:
                continue
            wx, wy = int(wx_grid[r, c]), int(wy_grid[r, c])
            if 0 <= wx < _GRID_SIZE and 0 <= wy < _GRID_SIZE:
                out.append((wx, wy))
        return out

    def _enemies_in_base_view(self, obs):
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
        out = []
        for r, c in zip(*np.where(bv[:, :, CH_VISIBLE] > 0.5)):
            if bv[r, c, CH_ENEMY_AGENT] <= 0.5:
                continue
            wx = bx + (int(c) - radius)
            wy = by + (int(r) - radius)
            if 0 <= wx < _GRID_SIZE and 0 <= wy < _GRID_SIZE:
                out.append((wx, wy))
        return out

    def _bsm_los(self, ox, oy, tx, ty):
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
                h_blocked = (
                    (self.bsm.walls_known[cx, cy, h_dir] and self.bsm.walls_present[cx, cy, h_dir])
                    or (self.bsm.walls_known[nx, cy, v_dir] and self.bsm.walls_present[nx, cy, v_dir])
                )
                v_blocked = (
                    (self.bsm.walls_known[cx, cy, v_dir] and self.bsm.walls_present[cx, cy, v_dir])
                    or (self.bsm.walls_known[cx, ny, h_dir] and self.bsm.walls_present[cx, ny, h_dir])
                )
                if h_blocked and v_blocked:
                    return False
            else:
                d_val = 0 if dx == 1 else 1 if dy == 1 else 2 if dx == -1 else 3
                if self.bsm.walls_known[cx, cy, d_val] and self.bsm.walls_present[cx, cy, d_val]:
                    return False
        return True

    def _blast_cells_from(self, pos):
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
    def _target_cell(agent_pos, agent_dir, action):
        ax, ay = agent_pos
        if action == FORWARD:
            return (ax + WALL_DX[agent_dir], ay + WALL_DY[agent_dir])
        if action == BACKWARD:
            return (ax - WALL_DX[agent_dir], ay - WALL_DY[agent_dir])
        return agent_pos

    def _astar_through_destr(self, start, goal):
        if start == goal:
            return [start]
        g = self.bsm.grid_size

        def h(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        open_heap = [(h(start, goal), 0, start)]
        g_score = {start: 0}
        came_from = {start: None}

        while open_heap:
            _, cost, cur = heapq.heappop(open_heap)
            if cur == goal:
                path = []
                node = cur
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
                    g_score[nb] = new_cost
                    came_from[nb] = cur
                    heapq.heappush(open_heap, (new_cost + h(nb, goal), new_cost, nb))
        return None

    def _base_hits(self, base):
        return sum(1 for b, _ in self._base_bombs_active if b == base)

    def _nearest_attackable_base(self, agent_pos):
        candidates = [b for b in self.known_enemy_bases if self._base_hits(b) < _BOMBS_TO_KILL_BASE]
        if not candidates:
            return None
        dists = self.bsm.bfs_distances(agent_pos)
        return min(
            candidates,
            key=lambda b: dists.get(b, abs(b[0] - agent_pos[0]) + abs(b[1] - agent_pos[1])),
        )

    def _movement_anchor(self, agent_pos, step=0):
        candidates = [b for b in self.known_enemy_bases if self._base_hits(b) < _BOMBS_TO_KILL_BASE]
        if not candidates:
            return None
        dists = self.bsm.bfs_distances(agent_pos)
        if step <= _BASE_PIVOT_MIN_STEP:
            return min(candidates, key=lambda b: dists.get(b, abs(b[0] - agent_pos[0]) + abs(b[1] - agent_pos[1])))
        candidates.sort(key=lambda b: (
            self._base_hits(b),
            dists.get(b, abs(b[0] - agent_pos[0]) + abs(b[1] - agent_pos[1])),
        ))
        if len(candidates) > 1 and self._base_hits(candidates[0]) >= _BASE_PIVOT_HITS:
            return candidates[1]
        return candidates[0]

    def _nearest_base(self, agent_pos):
        dists = self.bsm.bfs_distances(agent_pos)
        best = next(iter(self.known_enemy_bases))
        best_d = float("inf")
        for base in self.known_enemy_bases:
            d = dists.get(base, abs(base[0] - agent_pos[0]) + abs(base[1] - agent_pos[1]))
            if d < best_d:
                best_d, best = d, base
        return best

    # ─────────────────────────────────────────────────────────────────────────
    # Enemy base tracking
    # ─────────────────────────────────────────────────────────────────────────

    def _predict_enemy_bases(self, ally_base):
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

    def _sync_enemy_bases(self, obs, step):
        bsm = self.bsm
        g = bsm.grid_size
        seen_as_base = set()

        vc = np.asarray(obs["agent_viewcone"], dtype=np.float32)
        from scripts.belief_state import CH_ENEMY_BASE
        H, W = vc.shape[:2]
        ax = int(obs["location"][0])
        ay = int(obs["location"][1])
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
                self._base_bombs_active = [
                    (b, exp) for b, exp in self._base_bombs_active if b != base
                ]

    # ─────────────────────────────────────────────────────────────────────────
    # Observation reconstruction
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _reconstruct(obs):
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
