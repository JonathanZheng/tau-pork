"""ae_manager_v2.py — unified configurable Bomberman agent.

Identical algorithm to ae_manager.py, but every strategy flag and numeric
constant is read from a StrategyConfig instead of being hardcoded. Use
strategy_config.NAMED_CONFIGS to get a pre-built config for any named variant,
or build a custom StrategyConfig for new experiments.

    from strategy_config import config_new, StrategyConfig
    bot = AEManager(cfg=config_new())          # production behaviour
    bot = AEManager(cfg=StrategyConfig(
        aggressive_trapping_threshold=3,       # f2 only
        farm_wall_bomb=True,                   # f3 only
    ))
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
from strategy_config import StrategyConfig, config_new
from til_environment.helpers import supercover_line

# ── action indices ────────────────────────────────────────────────────────────
FORWARD    = 0
BACKWARD   = 1
TURN_LEFT  = 2
TURN_RIGHT = 3
STAY       = 4
PLACE_BOMB = 5

# ── env constants (fixed by game config — do not tune via StrategyConfig) ─────
_GRID_SIZE          = 16
_VC_LEFT            = 2
_VC_RIGHT           = 2
_VC_BEHIND          = 2
_VC_AHEAD           = 4
_BASE_VISION_RADIUS = 3
_BLAST_RADIUS       = 2
_BOMB_TIMER         = 4
_NUM_TEAMS          = 6

_DEFEND_THREAT_RADIUS = _BLAST_RADIUS + 2
_DEFEND_FARM_LEASH    = _BASE_VISION_RADIUS

_TILE_REWARD_RESOURCE = 2.0
_TILE_REWARD_MISSION  = 5.0
_TILE_REWARD_RECON    = 1.0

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
    def __init__(self, cfg: StrategyConfig | None = None,
                 num_teams: int = _NUM_TEAMS) -> None:
        self.cfg = cfg if cfg is not None else config_new()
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

        # f1: active-expiry tracking list (only used when cfg.dynamic_bomb_cap)
        self._base_bombs_active: list[tuple[tuple[int, int], int]] = []
        # baseline: lifetime counter dict
        self._base_bomb_counts: dict[tuple[int, int], int] = {}

        self._prev_enemy_positions: set[tuple[int, int]] = set()
        self.last_vectors: dict[tuple[int, int], tuple[int, int]] = {}

        self._enemy_pause_state: dict[tuple[int, int], tuple[int, int]] = {}
        self._enemy_pause_step: dict[tuple[int, int], int] = {}

        self._last_pos: tuple[int, int] | None = None
        self._last_action: int = STAY
        self._stuck_count: int = 0

        # confirmed_bomb_dodge: direct-observation planting tracker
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

    def _finalize(self, agent_pos, action, current_enemies, phase="") -> int:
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
        self._apply_bomb_clearance(step)

        # f1: prune expired active-bomb entries each step
        if self.cfg.dynamic_bomb_cap:
            self._base_bombs_active = [
                (b, exp) for b, exp in self._base_bombs_active if exp > step
            ]

        # confirmed_bomb_dodge: detect freshly planted bombs this step
        if self.cfg.confirmed_bomb_dodge:
            self._update_confirmed_planted(obs)

        self._blast_cache.clear()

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

        # ── Phase 0 — one-shot target_base selection ─────────────────────────
        if self.target_base is None and self.known_enemy_bases:
            self.target_base = self._pick_initial_target_base(agent_pos)

        if self.target_base is not None and self.target_base not in self.known_enemy_bases:
            self.target_base = (
                self._nearest_base(agent_pos) if self.known_enemy_bases else None
            )

        if frozen > 0:
            return self._finalize(agent_pos, STAY, current_enemies, "P1.frozen")

        burst_mode = self._is_burst_mode(agent_pos, current_enemies)

        defend_mode = (
            self.cfg.defend_mode
            and (not self.known_enemy_bases)
            and (self.bsm.ally_base_pos is not None)
        )
        base_view_enemies = self._enemies_in_base_view(obs) if defend_mode else []

        # Late-game: shift to farming when bases are gone OR when every known
        # base has already received its full bomb quota (agent can't contribute
        # further to destruction — farming is now the only productive action).
        if self.known_enemy_bases:
            if self.cfg.dynamic_bomb_cap:
                def _base_hits(b):
                    return sum(1 for b2, _ in self._base_bombs_active if b2 == b)
            else:
                def _base_hits(b):
                    return self._base_bomb_counts.get(b, 0)
            _all_bases_maxed = all(
                _base_hits(b) >= self.cfg.bombs_to_kill_base
                for b in self.known_enemy_bases
            )
        else:
            _all_bases_maxed = False
        late_game = self.cfg.late_game_farm_mode and (
            not self.known_enemy_bases or _all_bases_maxed
        )

        # ── Phase 3A — bomb any known base in our blast range ────────────────
        bomb_action, base_to_count = self._maybe_bomb_base(
            agent_pos, team_bombs, raw_mask
        )
        if bomb_action is not None:
            final = self._dodge_override(
                agent_pos, agent_dir, bomb_action, raw_mask, current_enemies
            )
            if final == PLACE_BOMB:
                if self.cfg.dynamic_bomb_cap:
                    if base_to_count is not None:
                        self._base_bombs_active.append(
                            (base_to_count, step + _BOMB_TIMER + 1)
                        )
                else:
                    if base_to_count is not None:
                        self._base_bomb_counts[base_to_count] = (
                            self._base_bomb_counts.get(base_to_count, 0) + 1
                        )
                self._record_bomb(agent_pos, step)
            phase = "P3A" if final == PLACE_BOMB else "P3A->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 3B — opportunistic enemy kill ──────────────────────────────
        # In late-game mode, skip normal enemy kills — farming is more valuable
        # than burning bombs on enemies who can escape. The only exception is a
        # definitively trapped enemy (min_safe == 999: zero escape routes).
        kill_action = None
        if not late_game:
            kill_action = self._maybe_bomb_enemy(
                agent_pos, team_bombs, raw_mask, current_enemies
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
            final = self._dodge_override(
                agent_pos, agent_dir, kill_action, raw_mask, current_enemies
            )
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            phase = "P3B" if final == PLACE_BOMB else "P3B->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 3C — anti-blocker bomb ─────────────────────────────────────
        blocker_action = self._maybe_bomb_blocker(
            agent_pos, team_bombs, raw_mask, current_enemies, movement_stuck
        )
        if blocker_action is not None:
            final = self._dodge_override(
                agent_pos, agent_dir, blocker_action, raw_mask, current_enemies
            )
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            phase = "P3C" if final == PLACE_BOMB else "P3C->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 4 — movement target ────────────────────────────────────────
        target = self._pick_movement_target(
            agent_pos, team_bombs, burst_mode, current_enemies, base_view_enemies
        )
        target = self._stabilize_target(agent_pos, target, team_bombs)
        if self._instr_enabled:
            self._instr_target = target

        # ── Phase 5 — wall-clearing bomb ─────────────────────────────────────
        wall_action = None
        if not defend_mode:
            # In late-game, skip base-wall and general-shortcut bombs: no bases
            # remain so these are pure resource waste. Farm-wall bombs (f3) are
            # still allowed because they specifically open paths to farm tiles.
            if not late_game:
                wall_action = self._maybe_bomb_wall_to_base(
                    agent_pos, team_bombs, raw_mask
                )
                if wall_action is None and not burst_mode:
                    wall_action = self._maybe_wall_bomb(
                        agent_pos, agent_dir, target, team_bombs, raw_mask
                    )
            # f3: farm wall bomb (runs in late_game too, since target is a farm tile)
            if wall_action is None and not burst_mode and self.cfg.farm_wall_bomb:
                wall_action = self._maybe_bomb_wall_for_farm(
                    agent_pos, target, team_bombs, raw_mask
                )
        if wall_action is not None:
            final = self._dodge_override(
                agent_pos, agent_dir, wall_action, raw_mask, current_enemies
            )
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            phase = "P5" if final == PLACE_BOMB else "P5->dodge"
            return self._finalize(agent_pos, final, current_enemies, phase)

        # ── Phase 6 — move ───────────────────────────────────────────────────
        if defend_mode and target == agent_pos and raw_mask[STAY]:
            action = STAY
        else:
            action = self._move_toward(agent_pos, agent_dir, target, raw_mask)
        evade_used = False
        collision_bombed = False

        if current_enemies:
            target_cell = self._target_cell(agent_pos, agent_dir, action)
            radius = self.cfg.collision_adjacent_radius
            adjacent_enemy = any(
                max(abs(ex - agent_pos[0]), abs(ey - agent_pos[1])) <= radius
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

        pre_dodge = action
        final = self._dodge_override(
            agent_pos, agent_dir, action, raw_mask, current_enemies
        )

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
    # confirmed_bomb_dodge helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _update_confirmed_planted(self, obs: dict) -> None:
        """Track bomb positions directly observed to have been planted this step."""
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

        current_visible: set[tuple[int, int]] = set()
        current_bombs:   set[tuple[int, int]] = set()
        for r, c in zip(*np.where(vc[:, :, CH_VISIBLE] > 0.5)):
            wx, wy = int(wx_grid[r, c]), int(wy_grid[r, c])
            if not (0 <= wx < _GRID_SIZE and 0 <= wy < _GRID_SIZE):
                continue
            pos = (wx, wy)
            current_visible.add(pos)
            if vc[r, c, CH_ENEMY_BOMB] > 0.5:
                current_bombs.add(pos)

        # A bomb is confirmed if the cell was visible last step WITHOUT a bomb
        # and now has one.
        newly_planted = (
            current_bombs
            - self._prev_bomb_cells
            & self._prev_visible_cells
        )
        self._confirmed_planted = (
            (self._confirmed_planted | newly_planted)
            & set(self.bsm.enemy_bombs.keys())
        )

        self._prev_visible_cells = current_visible
        self._prev_bomb_cells    = current_bombs

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 0 — pick initial target base
    # ─────────────────────────────────────────────────────────────────────────

    def _pick_initial_target_base(self, agent_pos) -> tuple[int, int] | None:
        bases = list(self.known_enemy_bases)
        if not bases:
            return None
        ax, ay = agent_pos
        bases.sort(key=lambda b: (b[0] - ax) ** 2 + (b[1] - ay) ** 2)
        candidates = bases[:2]
        if len(candidates) == 1:
            return candidates[0]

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
        new_vectors: dict[tuple[int, int], tuple[int, int]] = {}
        used: set[tuple[int, int]] = set()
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
    # Burst mode
    # ─────────────────────────────────────────────────────────────────────────

    def _is_burst_mode(self, agent_pos, current_enemies) -> bool:
        if self.target_base is None:
            return False
        bx, by = self.target_base
        if max(abs(agent_pos[0] - bx), abs(agent_pos[1] - by)) > _BLAST_RADIUS:
            return False
        nearby = sum(
            1 for (ex, ey) in current_enemies
            if max(abs(ex - bx), abs(ey - by)) <= 5
        )
        return nearby <= 1

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 2 — danger / dodge
    # ─────────────────────────────────────────────────────────────────────────

    def _danger_cells(self) -> set[tuple[int, int]]:
        danger: set[tuple[int, int]] = set()
        for (bx, by) in self.bsm.enemy_bombs:
            danger |= self._blast_cells_from((bx, by))
        return danger

    def _escape_dist(
        self,
        pos: tuple[int, int],
        blast: set[tuple[int, int]],
        current_enemies: list[tuple[int, int]] | None = None,
    ) -> int:
        if pos not in blast:
            return 0
        enemies_set = set(current_enemies) if (self.cfg.enemy_aware_dodge and current_enemies) else set()
        visited = {pos}
        frontier = [pos]
        for dist in range(1, _GRID_SIZE * 2):
            next_f = []
            for cx, cy in frontier:
                for d in range(4):
                    if self.bsm.walls_known[cx, cy, d] and self.bsm.walls_present[cx, cy, d]:
                        continue
                    nx, ny = cx + WALL_DX[d], cy + WALL_DY[d]
                    if not (0 <= nx < _GRID_SIZE and 0 <= ny < _GRID_SIZE):
                        continue
                    nb = (nx, ny)
                    if nb in visited:
                        continue
                    if nb in enemies_set:
                        continue
                    visited.add(nb)
                    if nb not in blast:
                        return dist
                    next_f.append(nb)
            frontier = next_f
            if not frontier:
                break
        return 999

    def _dodge_override(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        proposed: int,
        raw_mask: np.ndarray,
        current_enemies: list[tuple[int, int]] | None = None,
    ) -> int:
        if not self.bsm.enemy_bombs:
            return proposed

        if self.cfg.confirmed_bomb_dodge:
            return self._dodge_confirmed(
                agent_pos, agent_dir, proposed, raw_mask, current_enemies
            )
        return self._dodge_simple(agent_pos, agent_dir, proposed, raw_mask)

    def _dodge_simple(self, agent_pos, agent_dir, proposed, raw_mask) -> int:
        """Original ae_manager.py dodge logic."""
        target_cell = self._target_cell(agent_pos, agent_dir, proposed)
        for (bx, by), timer in self.bsm.enemy_bombs.items():
            blast = self._blast_cells_from((bx, by))
            esc_current = self._escape_dist(agent_pos, blast)
            esc_target  = self._escape_dist(target_cell, blast)
            if agent_pos in blast and esc_current >= timer:
                break
            entering_new = target_cell in blast and agent_pos not in blast
            margin = 1 if entering_new else 0
            if target_cell in blast and esc_target + margin >= timer:
                break
        else:
            return proposed

        danger = self._danger_cells()
        safe = self._bfs_to_safe(agent_pos, danger)
        if safe is None:
            return proposed
        step_action = self.bsm.first_step_action(agent_pos, agent_dir, safe)
        if step_action is not None and raw_mask[step_action]:
            return step_action
        for alt in (FORWARD, BACKWARD, TURN_RIGHT, TURN_LEFT, STAY):
            if not raw_mask[alt]:
                continue
            if self._target_cell(agent_pos, agent_dir, alt) not in danger:
                return alt
        return proposed

    def _dodge_confirmed(
        self, agent_pos, agent_dir, proposed, raw_mask, current_enemies
    ) -> int:
        """ae_manager_new.py dodge logic: confirmed-bomb timer, enemy-aware BFS,
        proactive evacuation."""

        def effective_timer(bx, by, timer):
            if not self.cfg.confirmed_bomb_dodge:
                return timer
            confirmed = (bx, by) in self._confirmed_planted
            return timer if confirmed else 1

        def cell_safe(action: int) -> bool:
            t_cell = self._target_cell(agent_pos, agent_dir, action)
            for (bx, by), timer in self.bsm.enemy_bombs.items():
                et = effective_timer(bx, by, timer)
                blast = self._blast_cells_from((bx, by))
                esc = self._escape_dist(t_cell, blast, current_enemies)
                entering_new = t_cell in blast and agent_pos not in blast
                margin = 1 if entering_new else 0
                if t_cell in blast and esc + margin >= et:
                    return False
            return True

        must_flee = False
        for (bx, by), timer in self.bsm.enemy_bombs.items():
            et = effective_timer(bx, by, timer)
            blast = self._blast_cells_from((bx, by))
            esc_cur = self._escape_dist(agent_pos, blast, current_enemies)
            if agent_pos in blast and esc_cur >= et:
                must_flee = True
                break

        proposed_safe = cell_safe(proposed)

        if not must_flee and proposed_safe:
            # proactive evacuation: refuse to idle in blast
            if self.cfg.proactive_evacuation:
                in_blast = any(
                    agent_pos in self._blast_cells_from((bx, by))
                    for (bx, by) in self.bsm.enemy_bombs
                )
                if in_blast and proposed in (STAY, TURN_LEFT, TURN_RIGHT):
                    pass  # fall through to find a moving action
                else:
                    return proposed
            else:
                return proposed

        legal_safe = []
        best_unsafe = proposed
        min_max_danger = float("inf")
        for alt in (FORWARD, BACKWARD, TURN_RIGHT, TURN_LEFT, STAY):
            if not raw_mask[alt]:
                continue
            t_cell = self._target_cell(agent_pos, agent_dir, alt)
            alt_is_safe = True
            action_max_danger = -float("inf")
            for (bx, by), timer in self.bsm.enemy_bombs.items():
                et = effective_timer(bx, by, timer)
                blast = self._blast_cells_from((bx, by))
                esc = self._escape_dist(t_cell, blast, current_enemies)
                entering_new = t_cell in blast and agent_pos not in blast
                margin = 1 if entering_new else 0
                if t_cell in blast:
                    dv = esc + margin - et
                    action_max_danger = max(action_max_danger, dv)
                    if dv >= 0:
                        alt_is_safe = False
            if alt_is_safe:
                legal_safe.append(alt)
            else:
                if action_max_danger < min_max_danger:
                    min_max_danger = action_max_danger
                    best_unsafe = alt

        if not legal_safe:
            return best_unsafe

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

    def _bfs_to_safe(
        self,
        agent_pos: tuple[int, int],
        danger: set[tuple[int, int]],
        current_enemies: list[tuple[int, int]] | None = None,
    ) -> tuple[int, int] | None:
        enemies_set = set(current_enemies) if (self.cfg.enemy_aware_dodge and current_enemies) else set()
        visited: set[tuple[int, int]] = {agent_pos}
        frontier = [agent_pos]
        first_any: tuple[int, int] | None = None
        first_in_base: tuple[int, int] | None = None
        depth = 0
        while frontier and depth < _GRID_SIZE * 2:
            next_f = []
            for cx, cy in frontier:
                for d in range(4):
                    if self.bsm.walls_known[cx, cy, d] and self.bsm.walls_present[cx, cy, d]:
                        continue
                    nx, ny = cx + WALL_DX[d], cy + WALL_DY[d]
                    if not (0 <= nx < _GRID_SIZE and 0 <= ny < _GRID_SIZE):
                        continue
                    nb = (nx, ny)
                    if nb in visited or nb in enemies_set:
                        continue
                    visited.add(nb)
                    if nb not in danger:
                        if first_any is None:
                            first_any = nb
                        if (self.target_base is not None
                                and self._in_base_blast(nb, self.target_base)):
                            first_in_base = nb
                    else:
                        next_f.append(nb)
                if first_in_base is not None:
                    return first_in_base
            if first_any is not None and first_in_base is None:
                return first_any
            frontier = next_f
            depth += 1
        return first_any

    def _in_base_blast(self, cell, base) -> bool:
        return base in self._blast_cells_from(cell)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3A — bomb known enemy base
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_base(self, agent_pos, team_bombs, raw_mask):
        if team_bombs <= 0 or not raw_mask[PLACE_BOMB]:
            return None, None
        ax, ay = agent_pos
        ordered = []
        if self.target_base is not None and self.target_base in self.known_enemy_bases:
            ordered.append(self.target_base)
        for b in self.known_enemy_bases:
            if b not in ordered:
                ordered.append(b)
        for base in ordered:
            bx, by = base
            if max(abs(ax - bx), abs(ay - by)) > _BLAST_RADIUS:
                continue
            if agent_pos != base and base not in self._blast_cells_from(agent_pos):
                continue
            if self.cfg.dynamic_bomb_cap:
                hits = sum(1 for b2, _ in self._base_bombs_active if b2 == base)
            else:
                hits = self._base_bomb_counts.get(base, 0)
            if hits >= self.cfg.bombs_to_kill_base:
                continue
            return PLACE_BOMB, base
        return None, None

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3B — opportunistic enemy kill
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_enemy(self, agent_pos, team_bombs, raw_mask, current_enemies):
        if team_bombs <= 0 or not raw_mask[PLACE_BOMB]:
            return None
        blast = self._blast_cells_from(agent_pos)
        threshold = self.cfg.aggressive_trapping_threshold
        for ex, ey in current_enemies:
            if (ex, ey) not in blast:
                continue
            vec = self.last_vectors.get((ex, ey))
            min_safe = self._enemy_min_safe_dist((ex, ey), blast, vec)
            if team_bombs >= threshold:
                if min_safe >= _BOMB_TIMER:
                    return PLACE_BOMB
            else:
                if min_safe > _BOMB_TIMER:
                    return PLACE_BOMB
        return None

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3C — anti-blocker bomb
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_blocker(self, agent_pos, team_bombs, raw_mask, current_enemies, movement_stuck):
        if not movement_stuck or team_bombs <= 0 or not raw_mask[PLACE_BOMB]:
            return None
        ax, ay = agent_pos
        for ex, ey in current_enemies:
            if max(abs(ex - ax), abs(ey - ay)) == 1:
                return PLACE_BOMB
        return None

    def _enemy_min_safe_dist(self, enemy_pos, blast, vector_hint=None) -> int:
        if enemy_pos not in blast:
            return 0
        visited: set[tuple[int, int]] = {enemy_pos}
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
                               current_enemies=None, base_threats=None):
        if team_bombs == 0:
            if self.cfg.zero_bomb_use_post_bases:
                return self._post_bases_target(
                    agent_pos, current_enemies or [], base_threats or [], team_bombs
                )
            res = self.bsm.nearest_known_tile(agent_pos, TileState.RESOURCE)
            if res is not None:
                return res
            frontier = self.bsm.center_biased_frontier(agent_pos)
            if frontier is not None:
                return frontier

        base = self._nearest_base(agent_pos) if self.known_enemy_bases else None
        if base == agent_pos:
            others = [b for b in self.known_enemy_bases if b != agent_pos]
            if others:
                dists = self.bsm.bfs_distances(agent_pos)
                base = min(
                    others,
                    key=lambda b: dists.get(b, abs(b[0] - agent_pos[0]) + abs(b[1] - agent_pos[1])),
                )
            else:
                base = None
        if base is None:
            return self._post_bases_target(
                agent_pos, current_enemies or [], base_threats or [], team_bombs
            )

        if burst_mode:
            budget = 0
        elif self.cfg.no_detour_at_high_supply and team_bombs >= 5:
            budget = 0
        elif team_bombs <= 2:
            budget = 4
        elif team_bombs <= 4:
            budget = 2
        else:
            budget = 1

        detour = self._pick_detour_tile(agent_pos, base, budget)
        return detour if detour is not None else base

    def _is_static_target(self, t) -> bool:
        return t is not None and (
            t in self.known_enemy_bases
            or t in self.bsm.known_missions
            or t in self.bsm.known_resources
            or t == self.bsm.ally_base_pos
        )

    def _stabilize_target(self, agent_pos, fresh, team_bombs: int = 0):
        cfg = self.cfg
        prev = self._committed_target
        if not self._is_static_target(fresh):
            self._committed_target = None
            self._committed_age = 0
            return fresh

        keep = prev
        if keep is not None and (
            keep == agent_pos
            or not self._is_static_target(keep)
            or self._committed_age >= cfg.target_commit_max
        ):
            keep = None

        # drop_unreachable_target_on_no_bombs (newer feature)
        if keep is not None and cfg.drop_unreachable_target_on_no_bombs and team_bombs == 0:
            if self.bsm.astar(agent_pos, keep) is None:
                through = self._astar_through_destr(agent_pos, keep)
                if through is not None and len(through) >= 2:
                    keep = None

        if keep is not None and keep != fresh:
            d_keep  = abs(keep[0] - agent_pos[0]) + abs(keep[1] - agent_pos[1])
            d_fresh = abs(fresh[0] - agent_pos[0]) + abs(fresh[1] - agent_pos[1])
            if d_fresh + cfg.target_switch_margin < d_keep:
                keep = fresh
        chosen = keep if keep is not None else fresh
        self._committed_age = self._committed_age + 1 if chosen == prev else 0
        self._committed_target = chosen
        return chosen

    def _post_bases_target(self, agent_pos, current_enemies, base_threats,
                           team_bombs: int = 0):
        home = self.bsm.ally_base_pos if self.cfg.defend_mode else None
        if home is None:
            # Late-game farm mode: score all known tiles simultaneously by
            # reward-per-distance so the agent always moves to the highest-
            # value pickup regardless of type ordering.
            if self.cfg.late_game_farm_mode:
                dists = self.bsm.bfs_distances(agent_pos)
                best_target, best_score = None, -1.0
                for m in self.bsm.known_missions:
                    d = dists.get(m)
                    if d is not None:
                        s = 5.0 / (d + 1)
                        if s > best_score:
                            best_score, best_target = s, m
                for r in self.bsm.known_resources:
                    d = dists.get(r)
                    if d is not None:
                        s = 2.0 / (d + 1)
                        if s > best_score:
                            best_score, best_target = s, r
                for rc in self.bsm.known_recons:
                    d = dists.get(rc)
                    if d is not None:
                        s = 1.0 / (d + 1)
                        if s > best_score:
                            best_score, best_target = s, rc
                return best_target or self.bsm.center_biased_frontier(agent_pos)

            # Baseline: greedy-nearest ordering.
            if current_enemies:
                return min(current_enemies, key=lambda e: max(abs(e[0] - agent_pos[0]),
                                                               abs(e[1] - agent_pos[1])))
            mis = self.bsm.nearest_known_tile(agent_pos, TileState.MISSION)
            if mis is not None:
                return mis
            res = self.bsm.nearest_known_tile(agent_pos, TileState.RESOURCE)
            if res is not None:
                return res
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

    def _pick_detour_tile(self, agent_pos, base, budget):
        if budget <= 0:
            return None
        agent_dists = self.bsm.bfs_distances(agent_pos)
        direct = agent_dists.get(base)
        if direct is None:
            return None
        base_dists = self.bsm.bfs_distances(base)
        candidates = []
        for pos in self.bsm.known_resources:
            d_tile = agent_dists.get(pos)
            d_tb   = base_dists.get(pos)
            if d_tile is None or d_tb is None:
                continue
            extra = int(d_tile + d_tb - direct)
            if extra > budget:
                continue
            candidates.append((pos, _TILE_REWARD_RESOURCE, max(extra, 0)))
        for pos in self.bsm.known_missions:
            d_tile = agent_dists.get(pos)
            d_tb   = base_dists.get(pos)
            if d_tile is None or d_tb is None:
                continue
            extra = int(d_tile + d_tb - direct)
            if extra > budget:
                continue
            candidates.append((pos, _TILE_REWARD_MISSION, max(extra, 0)))
        for pos in self.bsm.known_recons:
            d_tile = agent_dists.get(pos)
            d_tb   = base_dists.get(pos)
            if d_tile is None or d_tb is None:
                continue
            extra = int(d_tile + d_tb - direct)
            if extra > budget:
                continue
            candidates.append((pos, _TILE_REWARD_RECON, max(extra, 0)))
        if not candidates:
            return None
        candidates.sort(key=lambda c: c[1] / (c[2] + 1), reverse=True)
        return candidates[0][0]

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 5 — wall-clearing bombs
    # ─────────────────────────────────────────────────────────────────────────

    def _maybe_bomb_wall_to_base(self, agent_pos, team_bombs, raw_mask):
        if (team_bombs < self.cfg.wall_bomb_min_bombs
                or not raw_mask[PLACE_BOMB]
                or self._bomb_step >= 0):
            return None
        base = self.target_base
        if base is None or base not in self.known_enemy_bases:
            return None
        through = self._astar_through_destr(agent_pos, base)
        if not through or len(through) < 2:
            return None
        through_dist = len(through) - 1
        normal = self.bsm.astar(agent_pos, base)
        if normal is not None and (len(normal) - 1) - through_dist < self.cfg.wall_to_base_detour:
            return None
        ax, ay = agent_pos
        bx, by = base
        agent_to_base = max(abs(ax - bx), abs(ay - by))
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
            if max(abs(hx - bx), abs(hy - by)) > self.cfg.wall_to_base_near:
                continue
            if max(abs(hx - bx), abs(hy - by)) >= agent_to_base:
                continue
            return PLACE_BOMB
        return None

    def _maybe_wall_bomb(self, agent_pos, agent_dir, target, team_bombs, raw_mask):
        cfg = self.cfg
        if (team_bombs < cfg.wall_bomb_min_bombs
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
                if (self.bsm.walls_known[cx, cy, d]
                        and self.bsm.walls_present[cx, cy, d]):
                    if self.bsm.walls_destr[cx, cy, d]:
                        nx2, ny2 = cx + dx, cy + dy
                        if 0 <= nx2 < _GRID_SIZE and 0 <= ny2 < _GRID_SIZE:
                            hit_cell = (nx2, ny2)
                    break
                cx += dx; cy += dy
            if hit_cell is None:
                continue
            nx2, ny2 = hit_cell
            if ally_base is not None:
                new_base_dist = base_dists.get((nx2, ny2), abs(nx2 - bx) + abs(ny2 - by))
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
            dominant: set[int] = set()
            if abs(dx_to_t) >= abs(dy_to_t) and dx_to_t != 0:
                dominant.add(0 if dx_to_t > 0 else 2)
            if abs(dy_to_t) >= abs(dx_to_t) and dy_to_t != 0:
                dominant.add(1 if dy_to_t > 0 else 3)
            if agent_dir in dominant:
                return PLACE_BOMB
        return None

    def _maybe_bomb_wall_for_farm(self, agent_pos, target, team_bombs, raw_mask):
        """f3: bomb destructible walls that block the path to farm tiles."""
        if (team_bombs < self.cfg.wall_bomb_min_bombs
                or not raw_mask[PLACE_BOMB]
                or target is None
                or self._bomb_step >= 0):
            return None
        if target not in self.bsm.known_missions and target not in self.bsm.known_resources:
            return None
        through = self._astar_through_destr(agent_pos, target)
        if not through or len(through) < 2:
            return None
        through_dist = len(through) - 1
        normal = self.bsm.astar(agent_pos, target)
        if normal is not None and (len(normal) - 1) - through_dist < 4:
            return None
        nx, ny = through[1]
        ax, ay = agent_pos
        dx, dy = nx - ax, ny - ay
        d_step = _DIR_TO_D.get((dx, dy))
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
            cx += WALL_DX[d_step]; cy += WALL_DY[d_step]
        return None

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 6 — move
    # ─────────────────────────────────────────────────────────────────────────

    def _move_toward(self, agent_pos, agent_dir, target, raw_mask) -> int:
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
        penalty = self.cfg.blast_detour_penalty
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
                f = 1 + (penalty if nb in danger else 0) + c_nb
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
        penalty = self.cfg.blast_detour_penalty
        INF = 1 << 30
        dist: dict[tuple[int, int], int] = {source: 0}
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
                nc = c + 1 + (penalty if nb in danger else 0)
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
                cx += WALL_DX[d]; cy += WALL_DY[d]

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

    def _enemies_in_view(self, obs) -> list[tuple[int, int]]:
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

    def _enemies_in_base_view(self, obs) -> list[tuple[int, int]]:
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

    def _bsm_los(self, ox, oy, tx, ty) -> bool:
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

    def _blast_cells_from(self, pos) -> set[tuple[int, int]]:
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
    def _target_cell(agent_pos, agent_dir, action) -> tuple[int, int]:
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
        g_score: dict = {start: 0}
        came_from: dict = {start: None}
        while open_heap:
            _, cost, cur = heapq.heappop(open_heap)
            if cur == goal:
                path = []
                node = cur
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                return list(reversed(path))
            if cost > g_score.get(cur, 10 ** 9):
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
                if new_cost < g_score.get(nb, 10 ** 9):
                    g_score[nb] = new_cost
                    came_from[nb] = cur
                    heapq.heappush(open_heap, (new_cost + h(nb, goal), new_cost, nb))
        return None

    def _nearest_base(self, agent_pos) -> tuple[int, int]:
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

    def _predict_enemy_bases(self, ally_base) -> None:
        gs = _GRID_SIZE
        cx = (gs - 1) / 2.0
        cy = (gs - 1) / 2.0
        r  = 0.38 * gs
        bx, by = ally_base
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
        g   = bsm.grid_size
        seen_as_base: set[tuple[int, int]] = set()

        vc = np.asarray(obs["agent_viewcone"], dtype=np.float32)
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
            bvc = np.asarray(bvc, dtype=np.float32)
            BH, BW = bvc.shape[:2]
            radius = BH // 2
            bx2, by2 = bsm.ally_base_pos
            for row in range(BH):
                for col in range(BW):
                    if bvc[row, col, CH_VISIBLE] < 0.5:
                        continue
                    wx = bx2 + (col - radius)
                    wy = by2 + (row - radius)
                    if not (0 <= wx < g and 0 <= wy < g):
                        continue
                    if bvc[row, col, CH_ENEMY_BASE] > 0.5:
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
                self._base_bomb_counts.pop(base, None)
                self._base_bombs_active = [
                    (b, exp) for b, exp in self._base_bombs_active if b != base
                ]

    # ─────────────────────────────────────────────────────────────────────────
    # Instrumentation
    # ─────────────────────────────────────────────────────────────────────────

    def _extract_features(self, obs, agent_pos, agent_dir, team_bombs, frozen,
                          current_enemies, movement_stuck, step) -> dict:
        ax, ay = agent_pos

        def cheb(p):
            return max(abs(p[0] - ax), abs(p[1] - ay))

        bases = list(self.known_enemy_bases)
        if bases:
            nb = min(bases, key=cheb)
            base_dist, base_dx, base_dy = cheb(nb), nb[0] - ax, nb[1] - ay
        else:
            base_dist, base_dx, base_dy = -1, 0, 0
        if self.cfg.dynamic_bomb_cap:
            target_base_hits = (
                sum(1 for b, _ in self._base_bombs_active if b == self.target_base)
                if self.target_base else 0
            )
        else:
            target_base_hits = (
                self._base_bomb_counts.get(self.target_base, 0)
                if self.target_base else 0
            )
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
        res_near  = sum(1 for r in self.bsm.known_resources if cheb(r) <= 5)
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

    def _infer_option(self, phase, target, agent_pos) -> str:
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

    def _instr_log(self, agent_pos, action, phase) -> None:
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
    # Observation reconstruction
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
