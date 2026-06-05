"""AEManager — pure-algorithmic Bomberman agent.

Per-step decision pipeline (strict priority — first phase to return wins):

  Phase 0   One-shot init (step 0): pick `self.target_base` from the two
            angular-neighbor ring-predicted enemy bases, disambiguated by
            first-viewcone wall density.

  Phase 1   Persistent state update — BSM walls/tiles/visibility, enemy-base
            sync, wall-bomb clearance bookkeeping, enemy-identity tracking
            (per-enemy last movement vectors).

  Phase 2   Survival — combine BSM-persistent enemy-bomb dict with viewcone
            sightings, dodge when in blast cells with timer ≤ 1.  Prefers
            safe cells that ALSO remain in blast range of `target_base`,
            so we can attack and survive simultaneously.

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
            0 bombs → primary target becomes nearest resource (the "0-bomb
            farm fix" for the standstill bug).
            ≤ 2 bombs → +4 detour cap on the base path.
            ≤ 4 bombs → +2 detour cap.
            ≥ 5 bombs → +1 detour cap.

  Phase 5   Wall-clearing bomb — only when team_bombs ≥ 5, an A*-blocking
            destructible sits on the path, and the safety gate passes (no
            new opening closer to ally base, low enemy probability nearby).

  Phase 6   A* first-step toward movement target; legality fallback to STAY.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from scripts.belief_state import (
    CH_ENEMY_AGENT,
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
_WALL_DANGER_PROB    = 0.15        # heatmap threshold for "opening is unsafe"

# Tile reward values (bomberman_config.yaml rewards section).
_TILE_REWARD_RESOURCE = 2.0
_TILE_REWARD_MISSION  = 5.0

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
    def __init__(self) -> None:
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

        # Bombs landed on each known base; stop stacking when ≥ _BOMBS_TO_KILL_BASE.
        self._base_bomb_counts: dict[tuple[int, int], int] = {}

        # Enemy identity tracking — per-enemy last movement vector for kill gate.
        self._prev_enemy_positions: set[tuple[int, int]] = set()
        self.last_vectors: dict[tuple[int, int], tuple[int, int]] = {}

        # Bomb inference: detect second bomb on same cell from movement pattern.
        self._enemy_pause_state: dict[tuple[int, int], tuple[int, int]] = {}
        self._enemy_pause_step: dict[tuple[int, int], int] = {}

        # Deadlock detection: track if last movement action actually moved us.
        self._last_pos: tuple[int, int] | None = None
        self._last_action: int = STAY

        # Wall-bomb bookkeeping: which walls our most recent bomb will destroy.
        self._bomb_step: int = -1
        self._bomb_walls: list[tuple[int, int, int]] = []

        # Per-step blast-cell cache (cleared at top of every ae() call after
        # wall mutations are applied). Avoids repeating the Chebyshev+LOS
        # iteration for each bomb / candidate base / dodge candidate.
        self._blast_cache: dict[tuple[int, int], set[tuple[int, int]]] = {}

    # ─────────────────────────────────────────────────────────────────────────
    # Public entry point
    # ─────────────────────────────────────────────────────────────────────────

    def _finalize(
        self,
        agent_pos: tuple[int, int],
        action: int,
        current_enemies: list[tuple[int, int]],
    ) -> int:
        """Update per-step persistent state and return the action."""
        self._prev_enemy_positions = set(current_enemies)
        self._last_pos = agent_pos
        self._last_action = int(action) if action is not None else STAY
        return action

    def ae(self, observation: dict) -> int:
        obs  = self._reconstruct(observation)
        step = int(obs.get("step", 0))

        # ── Phase 1 — state update ───────────────────────────────────────────
        self.bsm.update(obs, step=step)
        self._sync_enemy_bases(obs, step)
        self._apply_bomb_clearance(step)
        # Walls may have been mutated above; reset blast cache for this step.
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

        # Deadlock detection: our last move action failed if we didn't change cell.
        movement_stuck = (
            self._last_pos is not None
            and agent_pos == self._last_pos
            and self._last_action in (FORWARD, BACKWARD)
        )

        # ── Phase 0 — one-shot target_base selection ─────────────────────────
        if self.target_base is None and self.known_enemy_bases:
            self.target_base = self._pick_initial_target_base(agent_pos)

        # If our target was destroyed, advance to next-nearest live base.
        if self.target_base is not None and self.target_base not in self.known_enemy_bases:
            self.target_base = (
                self._nearest_base(agent_pos) if self.known_enemy_bases else None
            )

        # Frozen agents can only STAY.
        if frozen > 0:
            return self._finalize(agent_pos, STAY, current_enemies)

        burst_mode = self._is_burst_mode(agent_pos, current_enemies)

        # ── Phase 3A — bomb any known base in our blast range ────────────────
        bomb_action, base_to_count = self._maybe_bomb_base(
            agent_pos, team_bombs, raw_mask
        )
        if bomb_action is not None:
            final = self._dodge_override(agent_pos, agent_dir, bomb_action, raw_mask)
            if final == PLACE_BOMB:
                self._base_bomb_counts[base_to_count] = (
                    self._base_bomb_counts.get(base_to_count, 0) + 1
                )
                self._record_bomb(agent_pos, step)
            return self._finalize(agent_pos, final, current_enemies)

        # ── Phase 3B — opportunistic enemy kill ──────────────────────────────
        kill_action = self._maybe_bomb_enemy(
            agent_pos, team_bombs, raw_mask, current_enemies
        )
        if kill_action is not None:
            final = self._dodge_override(agent_pos, agent_dir, kill_action, raw_mask)
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            return self._finalize(agent_pos, final, current_enemies)

        # ── Phase 3C — anti-blocker bomb (break agent-collision deadlock) ────
        blocker_action = self._maybe_bomb_blocker(
            agent_pos, team_bombs, raw_mask, current_enemies, movement_stuck
        )
        if blocker_action is not None:
            final = self._dodge_override(agent_pos, agent_dir, blocker_action, raw_mask)
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            return self._finalize(agent_pos, final, current_enemies)

        # ── Phase 4 — movement target ────────────────────────────────────────
        target = self._pick_movement_target(
            agent_pos, team_bombs, burst_mode, current_enemies
        )

        # ── Phase 5 — wall-clearing bomb (conservative) ──────────────────────
        if burst_mode:
            wall_action = None
        else:
            wall_action = self._maybe_wall_bomb(
                agent_pos, agent_dir, target, team_bombs, raw_mask
            )
        if wall_action is not None:
            final = self._dodge_override(agent_pos, agent_dir, wall_action, raw_mask)
            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
            return self._finalize(agent_pos, final, current_enemies)

        # ── Phase 6 — move ───────────────────────────────────────────────────
        action = self._move_toward(agent_pos, agent_dir, target, raw_mask)
        final = self._dodge_override(agent_pos, agent_dir, action, raw_mask)
        return self._finalize(agent_pos, final, current_enemies)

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
    ) -> bool:
        """True when we're in target_base blast range with ≤ 1 enemy nearby.
        In this state, skip wall bombs and detours to maximize base damage."""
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
    # Phase 2 — danger cells (combine persistent BSM + viewcone)
    # ─────────────────────────────────────────────────────────────────────────

    def _danger_cells(self) -> set[tuple[int, int]]:
        """All cells covered by any tracked enemy bomb (all timers)."""
        danger: set[tuple[int, int]] = set()
        for (bx, by), ticks in self.bsm.enemy_bombs.items():
            danger |= self._blast_cells_from((bx, by))
        return danger

    def _escape_dist(self, pos: tuple[int, int], blast: set[tuple[int, int]]) -> int:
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
    ) -> int:
        """Dynamic escape-time dodge: check each bomb's timer vs escape distance.
        Must flee current cell if escape_dist(current) > timer.
        Don't step to target if escape_dist(target) >= timer.
        """
        if not self.bsm.enemy_bombs:
            return proposed

        target_cell = self._target_cell(agent_pos, agent_dir, proposed)

        for (bx, by), timer in self.bsm.enemy_bombs.items():
            blast = self._blast_cells_from((bx, by))
            esc_current = self._escape_dist(agent_pos, blast)
            esc_target = self._escape_dist(target_cell, blast)

            # Must flee current position if we can't escape in time.
            if agent_pos in blast and esc_current > timer:
                break
            # Don't step into a cell we can't escape from in time.
            if target_cell in blast and esc_target >= timer:
                break
        else:
            # No bomb triggered dodge condition.
            return proposed

        # Dodge to nearest safe cell, preferring one in base blast range.
        danger = self._danger_cells()
        safe = self._bfs_to_safe(agent_pos, danger)
        if safe is None:
            return proposed

        step_action = self.bsm.first_step_action(agent_pos, agent_dir, safe)
        if step_action is not None and raw_mask[step_action]:
            return step_action

        # Final fallback — any legal action that doesn't step into danger.
        for alt in (FORWARD, BACKWARD, TURN_RIGHT, TURN_LEFT, STAY):
            if not raw_mask[alt]:
                continue
            if self._target_cell(agent_pos, agent_dir, alt) not in danger:
                return alt
        return proposed

    def _bfs_to_safe(
        self,
        agent_pos: tuple[int, int],
        danger: set[tuple[int, int]],
    ) -> tuple[int, int] | None:
        """BFS through passable cells. Returns the first safe cell that's ALSO
        in blast range of target_base if one is reachable at the same BFS
        depth as a non-base safe cell; otherwise returns the first safe cell
        found (any direction)."""
        visited: set[tuple[int, int]] = {agent_pos}
        frontier = [agent_pos]
        first_any: tuple[int, int] | None = None
        first_in_base: tuple[int, int] | None = None
        depth = 0
        max_depth = _GRID_SIZE * 2

        while frontier and depth < max_depth:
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
        # Prefer target_base, fall through to any other in-range known base.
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
            if agent_pos != base and not (base in self._blast_cells_from(agent_pos)):
                continue
            hits = self._base_bomb_counts.get(base, 0)
            if hits >= _BOMBS_TO_KILL_BASE:
                continue
            return PLACE_BOMB, base
        return None, None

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
        # No friendly-fire on our own base.
        ax, ay = agent_pos
        if self.bsm.ally_base_pos is not None:
            bx, by = self.bsm.ally_base_pos
            if max(abs(ax - bx), abs(ay - by)) <= _BLAST_RADIUS:
                return None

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
        team_bombs: int,
        raw_mask: np.ndarray,
        current_enemies: list[tuple[int, int]],
        movement_stuck: bool,
    ) -> int | None:
        """Plant a bomb to force an enemy off our path when we're deadlocked.

        Triggers when our previous movement action failed (we didn't move) AND
        an enemy is in any directly-adjacent cell. The bomb either forces them
        to flee (good — we can advance) or hits them if they stay (also good).
        Skip if our own base is within blast range (no friendly fire)."""
        if not movement_stuck or team_bombs <= 0 or not raw_mask[PLACE_BOMB]:
            return None
        # No friendly-fire on our own base.
        if self.bsm.ally_base_pos is not None:
            bx, by = self.bsm.ally_base_pos
            if max(abs(agent_pos[0] - bx), abs(agent_pos[1] - by)) <= _BLAST_RADIUS:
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
        current_enemies: list[tuple[int, int]] | None = None,
    ) -> tuple[int, int] | None:
        """Bomb-supply-sized detour budget. Zero-bomb → farm resources first.
        Burst mode forces detour budget to 0 (direct path to base).
        When all enemy bases are destroyed → attack/defend/farm-missions mode."""
        # Bug fix: zero bombs → farming is the path (don't STAY in base range).
        if team_bombs == 0:
            res = self.bsm.nearest_known_tile(agent_pos, TileState.RESOURCE)
            if res is not None:
                return res
            frontier = self.bsm.center_biased_frontier(agent_pos)
            if frontier is not None:
                return frontier
            # Last resort: head toward base anyway so we don't STAY.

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
            return self._post_bases_target(agent_pos, current_enemies or [])

        if burst_mode:
            budget = 0
        elif team_bombs <= 2:
            budget = 4
        elif team_bombs <= 4:
            budget = 2
        else:
            budget = 1

        detour = self._pick_detour_tile(agent_pos, base, budget)
        return detour if detour is not None else base

    def _post_bases_target(
        self,
        agent_pos: tuple[int, int],
        current_enemies: list[tuple[int, int]],
    ) -> tuple[int, int] | None:
        """Movement target when all enemy bases destroyed.
        Priority: attack (closest visible enemy) → farm missions (5pt) →
        farm resources (2pt) → explore frontier.

        Defense from enemy bombs is handled globally by _dodge_override
        regardless of which target is chosen here."""
        # 1. ATTACK — chase the closest visible enemy.
        if current_enemies:
            return min(
                current_enemies,
                key=lambda e: max(abs(e[0] - agent_pos[0]),
                                  abs(e[1] - agent_pos[1])),
            )

        # 2. FARM — missions are worth 5pt vs resources at 2pt, prefer missions.
        mis = self.bsm.nearest_known_tile(agent_pos, TileState.MISSION)
        if mis is not None:
            return mis
        res = self.bsm.nearest_known_tile(agent_pos, TileState.RESOURCE)
        if res is not None:
            return res
        return self.bsm.center_biased_frontier(agent_pos)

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

        if not candidates:
            return None
        candidates.sort(key=lambda c: c[1] / (c[2] + 1), reverse=True)
        return candidates[0][0]

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 5 — wall-clearing bomb
    # ─────────────────────────────────────────────────────────────────────────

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
            r0 = max(0, nx - 1); r1 = min(_GRID_SIZE, nx + 2)
            c0 = max(0, ny - 1); c1 = min(_GRID_SIZE, ny + 2)
            if float(np.mean(self.bsm.enemy_prob[r0:r1, c0:c1])) > _WALL_DANGER_PROB:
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

    def _move_toward(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        target: tuple[int, int] | None,
        raw_mask: np.ndarray,
    ) -> int:
        if target is not None and target != agent_pos:
            action = self.bsm.first_step_action(agent_pos, agent_dir, target)
            if action is not None and raw_mask[action]:
                return action
        # Fallback: any non-STAY legal action so we don't park.
        for a in (FORWARD, TURN_RIGHT, TURN_LEFT, BACKWARD):
            if raw_mask[a]:
                return a
        return STAY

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
        for k in range(1, _NUM_TEAMS):
            theta = theta_0 + 2.0 * math.pi * k / _NUM_TEAMS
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
                self._base_bomb_counts.pop(base, None)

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
