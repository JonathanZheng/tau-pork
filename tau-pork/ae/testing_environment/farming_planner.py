"""farming_planner.py — belief-map utility farming planner for ae_manager_v3.

Replaces the greedy _post_bases_target ordering with a per-tick utility scorer:

    score(target) = (tile_pts × P_alive  +  w × info_gain(target))
                    ────────────────────────────────────────────────
                               max(travel_steps, 1)

This optimises points-per-turn rather than total points, and correctly values
fast routes to cheap tiles over slow routes to expensive tiles.

No game-env dependency.  Only reads from a BeliefStateManager instance.
"""

from __future__ import annotations

from scripts.belief_state import BeliefStateManager, TileState

# Tile base point values (must match DEVELOPMENT_WORKFLOW.md scoring rules)
_PTS: dict[str, float] = {
    "MISSION":  5.0,
    "RESOURCE": 2.0,
    "RECON":    1.0,
}

_GRID_SIZE = 16


class FarmingPlanner:
    """Per-episode farming planner.  Instantiate once per AEManager instance.

    Call update() each tick *after* bsm.update() to track collected tiles,
    then call best_target() to obtain the highest-utility target cell.
    """

    def __init__(self, respawn_tau: int = 40,
                 info_gain_weight: float = 1.0,
                 frontier_radius: int = 3) -> None:
        self.respawn_tau       = max(respawn_tau, 1)
        self.info_gain_weight  = info_gain_weight
        self.frontier_radius   = frontier_radius

        # pos → (tile_type_str, collection_step)
        self._collected: dict[tuple[int, int], tuple[str, int]] = {}

        # Snapshot of tile sets from the *previous* tick, used to detect
        # collection events (tile present last tick, absent + cell visible now).
        self._prev_missions:  frozenset[tuple[int, int]] = frozenset()
        self._prev_resources: frozenset[tuple[int, int]] = frozenset()
        self._prev_recons:    frozenset[tuple[int, int]] = frozenset()

        # Cached info-gain map: pos → int (count of unseen cells within radius)
        # Rebuilt each tick in best_target().
        self._info_gain_cache: dict[tuple[int, int], int] = {}
        self._info_gain_step: int = -1

    # ─────────────────────────────────────────────────────────────────────────
    # Tick update — call once per step, after bsm.update()
    # ─────────────────────────────────────────────────────────────────────────

    def update(self, bsm: BeliefStateManager, step: int) -> None:
        """Detect tiles that disappeared from BSM this tick → mark collected."""
        cur_missions  = frozenset(bsm.known_missions)
        cur_resources = frozenset(bsm.known_resources)
        cur_recons    = frozenset(bsm.known_recons)

        for pos in self._prev_missions - cur_missions:
            if bsm.cell_seen[pos[0], pos[1]] and bsm.tile_state[pos[0], pos[1]] == TileState.EMPTY:
                self._collected[pos] = ("MISSION", step)
        for pos in self._prev_resources - cur_resources:
            if bsm.cell_seen[pos[0], pos[1]] and bsm.tile_state[pos[0], pos[1]] == TileState.EMPTY:
                self._collected[pos] = ("RESOURCE", step)
        for pos in self._prev_recons - cur_recons:
            if bsm.cell_seen[pos[0], pos[1]] and bsm.tile_state[pos[0], pos[1]] == TileState.EMPTY:
                self._collected[pos] = ("RECON", step)

        # Remove entries that have been re-confirmed as present (tile respawned
        # and BSM has picked them up again).
        for pos in list(self._collected):
            if (pos in cur_missions or pos in cur_resources or pos in cur_recons):
                del self._collected[pos]

        self._prev_missions  = cur_missions
        self._prev_resources = cur_resources
        self._prev_recons    = cur_recons

    # ─────────────────────────────────────────────────────────────────────────
    # Main scoring entry point
    # ─────────────────────────────────────────────────────────────────────────

    def best_target(
        self,
        bsm: BeliefStateManager,
        agent_pos: tuple[int, int],
        step: int,
    ) -> tuple[int, int] | None:
        """Return the highest-utility target cell, or None if nothing is known."""
        dists = bsm.bfs_distances(agent_pos)

        # Build info-gain map once per tick (keyed by step to avoid rebuilding
        # multiple times if best_target is called twice in the same tick).
        if self._info_gain_step != step:
            self._info_gain_cache = self._compute_info_gain(bsm)
            self._info_gain_step  = step

        best_target: tuple[int, int] | None = None
        best_score: float = -1.0

        # ── Score currently known tiles (P_alive = 1.0) ───────────────────
        for pos in bsm.known_missions:
            s = self._score(pos, "MISSION", 1.0, dists, step)
            if s > best_score:
                best_score, best_target = s, pos
        for pos in bsm.known_resources:
            s = self._score(pos, "RESOURCE", 1.0, dists, step)
            if s > best_score:
                best_score, best_target = s, pos
        for pos in bsm.known_recons:
            s = self._score(pos, "RECON", 1.0, dists, step)
            if s > best_score:
                best_score, best_target = s, pos

        # ── Score estimated respawns (P_alive ramps 0 → 1 over respawn_tau) ─
        for pos, (tile_type, cstep) in self._collected.items():
            age = step - cstep
            p_alive = min(1.0, age / self.respawn_tau)
            if p_alive < 0.05:
                continue
            s = self._score(pos, tile_type, p_alive, dists, step)
            if s > best_score:
                best_score, best_target = s, pos

        # ── Score frontier cells for exploration ──────────────────────────
        if self.info_gain_weight > 0.0:
            for pos, ig in self._info_gain_cache.items():
                if ig <= 0:
                    continue
                d = dists.get(pos)
                if d is None:
                    continue
                s = (self.info_gain_weight * ig) / max(d, 1)
                if s > best_score:
                    best_score, best_target = s, pos

        return best_target

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _score(
        self,
        pos: tuple[int, int],
        tile_type: str,
        p_alive: float,
        dists: dict[tuple[int, int], int],
        step: int,
    ) -> float:
        d = dists.get(pos)
        if d is None:
            return -1.0
        tile_pts = _PTS.get(tile_type, 0.0)
        ig = self._info_gain_cache.get(pos, 0)
        numerator = tile_pts * p_alive + self.info_gain_weight * ig
        return numerator / max(d, 1)

    def _compute_info_gain(self, bsm: BeliefStateManager) -> dict[tuple[int, int], int]:
        """For every reachable candidate cell, count unseen cells within
        frontier_radius.  Uses a fast prepass: build a sum-table over the
        unseen mask and query each candidate with a square window.

        Returns a sparse dict of pos → info_gain (only non-zero entries).
        """
        g = _GRID_SIZE
        r = self.frontier_radius

        # Build 2-D unseen count with a sliding window via prefix sums.
        # unseen[x, y] = 1 if not cell_seen, else 0.
        unseen = (~bsm.cell_seen).astype(int)   # shape (g, g)

        # Prefix sum: P[i, j] = sum of unseen[0:i, 0:j]
        P = unseen.cumsum(axis=0).cumsum(axis=1)

        def _window_sum(x0, y0, x1, y1):
            """Inclusive sum over [x0..x1, y0..y1]."""
            x0 = max(x0, 0); y0 = max(y0, 0)
            x1 = min(x1, g - 1); y1 = min(y1, g - 1)
            if x0 > x1 or y0 > y1:
                return 0
            s = P[x1, y1]
            if x0 > 0:
                s -= P[x0 - 1, y1]
            if y0 > 0:
                s -= P[x1, y0 - 1]
            if x0 > 0 and y0 > 0:
                s += P[x0 - 1, y0 - 1]
            return int(s)

        # Candidate positions: known tiles + collected tiles + frontier
        candidates: set[tuple[int, int]] = set()
        candidates.update(bsm.known_missions)
        candidates.update(bsm.known_resources)
        candidates.update(bsm.known_recons)
        candidates.update(self._collected.keys())

        # Frontier cells: seen cells adjacent to unseen cells
        for x in range(g):
            for y in range(g):
                if not bsm.cell_seen[x, y]:
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < g and 0 <= ny < g and bsm.cell_seen[nx, ny]:
                            candidates.add((x, y))
                            break

        result: dict[tuple[int, int], int] = {}
        for pos in candidates:
            px, py = pos
            ig = _window_sum(px - r, py - r, px + r, py + r)
            if ig > 0:
                result[pos] = ig
        return result
