"""
belief_state.py — Persistent POMDP belief state for the Bomberman agent.

This is the memory layer that converts the partial-observability problem into
something much closer to an MDP.  Every step the agent integrates its 7×5
viewcone into a 16×16 global map so it remembers walls, tile locations and
enemy positions even after they leave its viewcone.

Coordinate system
-----------------
(x, y) where x increases EAST (+x = Direction.RIGHT movement),
             y increases SOUTH (+y = Direction.DOWN movement).

Viewcone layout (confirmed from helpers.view_to_world)
-------------------------------------------------------
The viewcone array has shape (H=length, W=width, C=25) where:
  length = behind + ahead + 1  = 7  (dim-0 = behind→ahead axis)
  width  = left   + right  + 1 = 5  (dim-1 = left→right axis)

Agent sits at viewcone index (r=left, c=behind) = (2, 2) for default config.
  (idx_to_view subtracts (viewcone[0]=left, viewcone[2]=behind) to get view_coord;
   view_to_world then maps view_coord to world for each facing direction.)

Wall channels in the viewcone are in WORLD frame (not viewcone-relative):
  CH 1 = WALL_RIGHT = east edge of that world cell
  CH 2 = WALL_DOWN  = south edge
  CH 3 = WALL_LEFT  = west edge
  CH 4 = WALL_UP    = north edge
"""

from __future__ import annotations

import heapq
from collections import deque
from enum import IntEnum
from typing import Optional

import numpy as np

# ── viewcone channel indices (from observation.ViewChannel) ──────────────────
CH_VISIBLE          = 0
CH_WALL_RIGHT       = 1
CH_WALL_DOWN        = 2
CH_WALL_LEFT        = 3
CH_WALL_UP          = 4
CH_TILE_RECON       = 6
CH_TILE_MISSION     = 7
CH_TILE_RESOURCE    = 8
CH_ALLY_AGENT       = 9
CH_ENEMY_AGENT      = 10
CH_ALLY_BASE        = 11
CH_ENEMY_BASE       = 12
CH_DESTR_WALL_RIGHT = 13
CH_DESTR_WALL_DOWN  = 14
CH_DESTR_WALL_LEFT  = 15
CH_DESTR_WALL_UP    = 16
CH_ALLY_BOMB        = 17
CH_ENEMY_BOMB       = 18
CH_ALLY_BOMB_TIMER  = 19
CH_ENEMY_BOMB_TIMER = 20
CH_ENEMY_BASE_HEALTH = 24

# Wall direction index: 0=RIGHT(east), 1=DOWN(south), 2=LEFT(west), 3=UP(north)
# Maps wall direction → (dx, dy) in world space
WALL_DX = [1, 0, -1, 0]
WALL_DY = [0, 1,  0, -1]
# Opposite wall direction (for symmetric updates)
OPP_DIR = [2, 3, 0, 1]
# Channel index in viewcone for each wall direction
WALL_CH  = [CH_WALL_RIGHT, CH_WALL_DOWN, CH_WALL_LEFT, CH_WALL_UP]
DESTR_CH = [CH_DESTR_WALL_RIGHT, CH_DESTR_WALL_DOWN, CH_DESTR_WALL_LEFT, CH_DESTR_WALL_UP]

# Normalisation constant for A* distances
MAX_DIST_NORM = 32.0   # slightly larger than 16√2 ≈ 22.6


class TileState(IntEnum):
    UNKNOWN  = 0
    EMPTY    = 1
    RESOURCE = 2
    MISSION  = 3
    RECON    = 4


def _world_coords_for_viewcone(
    ax: int, ay: int,
    direction: int,
    H: int, W: int,
    vc_left: int, vc_behind: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorised map from viewcone numpy indices → world (x, y).

    Returns two (H, W) int32 arrays: wx, wy.

    Derivation — view_coord = (r - vc_left, c - vc_behind):
      RIGHT (0): world = agent + view_coord           → wx=ax+r-l, wy=ay+c-b
      DOWN  (1): world = agent - (vc_y, -vc_x)        → wx=ax-(c-b), wy=ay+(r-l)
      LEFT  (2): world = agent - view_coord           → wx=ax-r+l, wy=ay-c+b
      UP    (3): world = agent + (vc_y, -vc_x)        → wx=ax+(c-b), wy=ay-(r-l)
    """
    r = np.arange(H, dtype=np.int32)
    c = np.arange(W, dtype=np.int32)
    vc_x = r - vc_left    # (H,)   forward/backward offset in view-coord
    vc_y = c - vc_behind  # (W,)   lateral offset in view-coord

    # Outer product grids: (H, W)
    VX = np.outer(vc_x, np.ones(W, dtype=np.int32))  # (H, W)
    VY = np.outer(np.ones(H, dtype=np.int32), vc_y)  # (H, W)

    if direction == 0:   # RIGHT
        wx = ax + VX
        wy = ay + VY
    elif direction == 1: # DOWN
        wx = ax - VY
        wy = ay + VX
    elif direction == 2: # LEFT
        wx = ax - VX
        wy = ay - VY
    else:                # UP  (3)
        wx = ax + VY
        wy = ay - VX

    return wx.astype(np.int32), wy.astype(np.int32)


class BeliefStateManager:
    """
    Maintains a persistent belief state across timesteps within one episode.

    Usage
    -----
    bsm = BeliefStateManager()
    bsm.reset()
    # each step, BEFORE choosing an action:
    bsm.update(obs_dict, step=current_step)
    """

    def __init__(
        self,
        grid_size: int = 16,
        vc_left:   int = 2,
        vc_right:  int = 2,
        vc_behind: int = 2,
        vc_ahead:  int = 4,
        base_vision_radius: int = 3,
    ) -> None:
        self.grid_size = grid_size
        self.vc_left   = vc_left
        self.vc_right  = vc_right
        self.vc_behind = vc_behind
        self.vc_ahead  = vc_ahead
        self.base_vision_radius = base_vision_radius

        # Derived viewcone dimensions
        self.vc_H = vc_behind + vc_ahead + 1   # 7
        self.vc_W = vc_left   + vc_right  + 1  # 5
        # Agent index in viewcone array
        self.vc_agent_r = vc_left    # = 2
        self.vc_agent_c = vc_behind  # = 2

        self.reset()

    # ─────────────────────────────────────────────────────────────────────────
    # Episode lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear all belief state for a new episode."""
        g = self.grid_size

        # Wall knowledge: shape (g, g, 4), directions 0=R,1=D,2=L,3=U
        self.walls_known   = np.zeros((g, g, 4), dtype=bool)  # have we observed this edge?
        self.walls_present = np.zeros((g, g, 4), dtype=bool)  # is the wall actually there?
        self.walls_destr   = np.zeros((g, g, 4), dtype=bool)  # is it destructible?

        # Tile state per world cell
        self.tile_state  = np.full((g, g), TileState.UNKNOWN, dtype=np.int8)
        self.cell_seen   = np.zeros((g, g), dtype=bool)   # ever in our viewcone?
        self.tile_seen_step = np.full((g, g), -1, dtype=np.int32)

        # Entity positions
        self.ally_base_pos:  Optional[tuple[int, int]] = None
        self.enemy_base_pos: Optional[tuple[int, int]] = None
        self.enemy_base_health: float = 1.0

        # Known collectible positions
        self.known_resources: set[tuple[int, int]] = set()
        self.known_missions:  set[tuple[int, int]] = set()
        self.known_recons:    set[tuple[int, int]] = set()

        # Persistent enemy-bomb tracker: position → ticks-remaining.
        # Refreshed from viewcone on sighting; decremented while off-view; dropped
        # when ticks ≤ 0 or when the cell becomes visible without a bomb.
        self.enemy_bombs: dict[tuple[int, int], int] = {}

        # Enemy probability map: P(enemy present at cell) summing to 1
        self.enemy_prob = np.ones((g, g), dtype=np.float32) / (g * g)

        self._step = 0
        self._last_agent_pos: Optional[tuple[int, int]] = None
        self._prior_initialized = False

        # Cached BFS from ally base — recomputed only when ally_base_pos is first set.
        # The base never moves so this is valid for the entire episode.
        self._base_dists: dict[tuple[int, int], int] = {}

    # ─────────────────────────────────────────────────────────────────────────
    # Belief update
    # ─────────────────────────────────────────────────────────────────────────

    def update(self, obs: dict, step: int) -> None:
        """Integrate a new observation into the global belief state."""
        self._step = step

        ax = int(obs["location"][0])
        ay = int(obs["location"][1])
        direction = int(obs["direction"])
        self._last_agent_pos = (ax, ay)

        vc = np.asarray(obs["agent_viewcone"], dtype=np.float32)   # (H, W, 25)
        H, W = vc.shape[:2]

        # Vectorised world-coord grid for every viewcone cell
        wx_grid, wy_grid = _world_coords_for_viewcone(
            ax, ay, direction, H, W, self.vc_left, self.vc_behind
        )

        visible_mask = vc[:, :, CH_VISIBLE] > 0.5   # (H, W)

        # Collect visible-this-step cells and enemy bomb observations so we can
        # diff against `self.enemy_bombs` after the main scan.
        visible_cells_this_step: set[tuple[int, int]] = set()
        bomb_obs_this_step: dict[tuple[int, int], int] = {}

        # Iterate over visible cells and update belief
        vis_rows, vis_cols = np.where(visible_mask)
        for idx in range(len(vis_rows)):
            r, c = int(vis_rows[idx]), int(vis_cols[idx])
            wx, wy = int(wx_grid[r, c]), int(wy_grid[r, c])

            if not (0 <= wx < self.grid_size and 0 <= wy < self.grid_size):
                continue

            self.cell_seen[wx, wy] = True
            self.tile_seen_step[wx, wy] = step
            visible_cells_this_step.add((wx, wy))

            if vc[r, c, CH_ENEMY_BOMB] > 0.5:
                ticks_raw = float(vc[r, c, CH_ENEMY_BOMB_TIMER])
                bomb_obs_this_step[(wx, wy)] = max(1, int(round(ticks_raw)))

            # Update wall edges (world-frame channels, no rotation needed)
            for d in range(4):
                present     = vc[r, c, WALL_CH[d]] > 0.5
                destructible = vc[r, c, DESTR_CH[d]] > 0.5
                self._set_wall(wx, wy, d, present, destructible)

            # Update tile type
            if vc[r, c, CH_TILE_RESOURCE] > 0.5:
                self.tile_state[wx, wy] = TileState.RESOURCE
                self.known_resources.add((wx, wy))
            elif vc[r, c, CH_TILE_MISSION] > 0.5:
                self.tile_state[wx, wy] = TileState.MISSION
                self.known_missions.add((wx, wy))
            elif vc[r, c, CH_TILE_RECON] > 0.5:
                self.tile_state[wx, wy] = TileState.RECON
                self.known_recons.add((wx, wy))
            else:
                # Cell is visible and empty — remove stale objective records
                prev = self.tile_state[wx, wy]
                self.tile_state[wx, wy] = TileState.EMPTY
                if prev == TileState.RESOURCE:
                    self.known_resources.discard((wx, wy))
                elif prev == TileState.MISSION:
                    self.known_missions.discard((wx, wy))
                elif prev == TileState.RECON:
                    self.known_recons.discard((wx, wy))

            # Entity tracking
            if vc[r, c, CH_ALLY_BASE] > 0.5:
                if self.ally_base_pos != (wx, wy):
                    self.ally_base_pos = (wx, wy)
                    self._base_dists = {}   # invalidate cache

            if vc[r, c, CH_ENEMY_BASE] > 0.5:
                self.enemy_base_pos = (wx, wy)
                self.enemy_base_health = float(vc[r, c, CH_ENEMY_BASE_HEALTH])

            # Enemy probability update: spike on sighting, zero on clear
            if vc[r, c, CH_ENEMY_AGENT] > 0.5:
                self.enemy_prob *= 0.6
                self.enemy_prob[wx, wy] += 0.4
            else:
                self.enemy_prob[wx, wy] = 0.0

        # ── reconcile persistent enemy bomb tracker ──────────────────────────
        # Refresh ticks for sighted bombs, decrement off-view entries, drop
        # entries whose cell is visible-without-bomb or whose ticks expired.
        # Off-view bombs are pre-decremented (simulating the current step's
        # upkeep), so BSM timer = engine timer - 1.  Keep until BSM timer < 0
        # (i.e. engine timer has reached 0 and the bomb detonated).
        new_bombs: dict[tuple[int, int], int] = {}
        for pos, ticks in self.enemy_bombs.items():
            if pos in bomb_obs_this_step:
                new_bombs[pos] = bomb_obs_this_step[pos]
            elif pos in visible_cells_this_step:
                continue  # visible but no bomb → gone
            else:
                new_ticks = ticks - 1
                if new_ticks >= 0:
                    new_bombs[pos] = new_ticks
        for pos, ticks in bomb_obs_this_step.items():
            new_bombs.setdefault(pos, ticks)
        self.enemy_bombs = new_bombs

        # Normalise enemy prob
        ep_sum = self.enemy_prob.sum()
        if ep_sum > 1e-8:
            self.enemy_prob /= ep_sum
        else:
            self.enemy_prob[:] = 1.0 / (self.grid_size ** 2)

        # Diffuse: enemies can move 1 tile per step
        self._diffuse_enemy_prob()

        # Also update from base viewcone (fixed square around ally base)
        self._update_base_viewcone(obs)

        # Infer ally_base_pos from obs if not yet sighted
        if self.ally_base_pos is None:
            bl = obs.get("base_location")
            if bl is not None:
                self.ally_base_pos = (int(bl[0]), int(bl[1]))
                self._base_dists = {}   # invalidate cache

        # Structural prior: once we know our base, initialise enemy prob with Gaussian
        if not self._prior_initialized and self.ally_base_pos is not None:
            self._init_enemy_prior()

    def _set_wall(self, wx: int, wy: int, d: int, present: bool, destr: bool) -> None:
        """Mark a wall edge as known and propagate symmetrically to neighbour."""
        self.walls_known[wx, wy, d]   = True
        self.walls_present[wx, wy, d] = present
        if destr:
            self.walls_destr[wx, wy, d] = True

        nx = wx + WALL_DX[d]
        ny = wy + WALL_DY[d]
        od = OPP_DIR[d]
        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
            self.walls_known[nx, ny, od]   = True
            self.walls_present[nx, ny, od] = present
            if destr:
                self.walls_destr[nx, ny, od] = True

    def _diffuse_enemy_prob(self) -> None:
        """
        Wall-aware enemy diffusion.

        Probability can only flow across an edge if that edge is NOT a confirmed
        wall (walls_known & walls_present).  Unknown edges are treated as open
        (optimistic, same policy as A*).  This prevents probability from leaking
        through known structural walls.
        """
        g = self.grid_size
        stay_frac   = 0.5
        spread_frac = (1.0 - stay_frac) / 4.0
        ep = self.enemy_prob

        # can_right[x, y] = True if we can move from (x,y) east → (x+1, y)
        # Direction 0 = RIGHT = east
        can_right = ~(self.walls_known[:g-1, :, 0] & self.walls_present[:g-1, :, 0])  # (g-1, g)
        # Direction 1 = DOWN = south
        can_down  = ~(self.walls_known[:, :g-1, 1] & self.walls_present[:, :g-1, 1])  # (g, g-1)

        new_prob = ep * stay_frac

        # Spread rightward (x → x+1) only where no confirmed east wall
        new_prob[1:,  :] += ep[:g-1, :] * spread_frac * can_right    # from x-1 → x
        new_prob[:g-1, :] += ep[1:,  :] * spread_frac * can_right    # from x+1 → x (west wall = same edge)

        # Spread downward (y → y+1) only where no confirmed south wall
        new_prob[:,  1:] += ep[:, :g-1] * spread_frac * can_down     # from y-1 → y
        new_prob[:, :g-1] += ep[:,  1:] * spread_frac * can_down     # from y+1 → y

        self.enemy_prob = np.clip(new_prob, 0.0, None)
        s = self.enemy_prob.sum()
        if s > 1e-8:
            self.enemy_prob /= s

    def _init_enemy_prior(self) -> None:
        """
        Initialise the enemy probability map with a Gaussian centred on the
        estimated enemy start position (180° rotation of our base).

        Called once, the first time we know our ally base position.
        """
        self._prior_initialized = True
        g  = self.grid_size
        ex, ey = self.estimate_enemy_base()
        sigma  = g / 4.0   # ~4 cells for a 16×16 grid

        xs = np.arange(g, dtype=np.float32)
        ys = np.arange(g, dtype=np.float32)
        XX, YY = np.meshgrid(xs, ys, indexing="ij")  # (g, g)
        prior = np.exp(-((XX - ex) ** 2 + (YY - ey) ** 2) / (2 * sigma ** 2))
        prior = prior.astype(np.float32)

        # Blend 70% Gaussian prior + 30% existing uniform to keep some entropy
        blended = 0.7 * prior + 0.3 * self.enemy_prob
        s = blended.sum()
        if s > 1e-8:
            self.enemy_prob = blended / s

    def _update_base_viewcone(self, obs: dict) -> None:
        """Integrate the ally-base square viewcone (fixed orientation)."""
        if self.ally_base_pos is None:
            return
        bx, by = self.ally_base_pos
        bv = np.asarray(obs.get("base_viewcone"), dtype=np.float32)
        if bv is None or bv.ndim < 3:
            return
        BH, BW = bv.shape[:2]
        radius = BH // 2  # 3 for default config

        for r in range(BH):
            for c in range(BW):
                if bv[r, c, CH_VISIBLE] < 0.5:
                    continue
                wx = bx + (c - radius)
                wy = by + (r - radius)
                if not (0 <= wx < self.grid_size and 0 <= wy < self.grid_size):
                    continue
                if bv[r, c, CH_ENEMY_AGENT] > 0.5:
                    self.enemy_prob *= 0.7
                    self.enemy_prob[wx, wy] += 0.3
                else:
                    self.enemy_prob[wx, wy] = 0.0

    # ─────────────────────────────────────────────────────────────────────────
    # Pathfinding (A*)
    # ─────────────────────────────────────────────────────────────────────────

    def is_passable(self, x: int, y: int, d: int) -> bool:
        """
        Can we move from (x,y) in direction d?

        Unknown walls are optimistically assumed passable (drives exploration).
        Known structural walls block; destructible walls also block (conservative —
        agent must bomb them first, which the heuristic manager handles).
        Grid boundaries always block.
        """
        nx = x + WALL_DX[d]
        ny = y + WALL_DY[d]
        if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
            return False
        if self.walls_known[x, y, d] and self.walls_present[x, y, d]:
            return False   # known wall (structural or destructible)
        return True

    def astar(self, start: tuple[int, int], goal: tuple[int, int]) -> Optional[list]:
        """
        A* on the belief map.  Unknown cells are traversable.
        Returns path as list of (x,y) positions including start and goal,
        or None if goal is unreachable even with optimistic assumptions.
        """
        if start == goal:
            return [start]

        def h(a: tuple, b: tuple) -> int:
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        open_heap: list = [(h(start, goal), 0, start)]
        g_score: dict[tuple, int] = {start: 0}
        came_from: dict[tuple, Optional[tuple]] = {start: None}

        while open_heap:
            _, g, cur = heapq.heappop(open_heap)

            if cur == goal:
                path: list = []
                node: Optional[tuple] = cur
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                return list(reversed(path))

            if g > g_score.get(cur, 10**9):
                continue

            cx, cy = cur
            for d in range(4):
                if not self.is_passable(cx, cy, d):
                    continue
                nb = (cx + WALL_DX[d], cy + WALL_DY[d])
                new_g = g + 1
                if new_g < g_score.get(nb, 10**9):
                    g_score[nb] = new_g
                    came_from[nb] = cur
                    heapq.heappush(open_heap, (new_g + h(nb, goal), new_g, nb))

        return None  # unreachable (shouldn't happen with optimistic walls)

    def astar_distance(self, start: tuple[int, int], goal: tuple[int, int]) -> float:
        """A* distance, falling back to Manhattan if path not found."""
        if start == goal:
            return 0.0
        path = self.astar(start, goal)
        if path is None:
            return float(abs(start[0] - goal[0]) + abs(start[1] - goal[1]))
        return float(len(path) - 1)

    def first_step_action(
        self,
        pos: tuple[int, int],
        direction: int,
        goal: tuple[int, int],
    ) -> Optional[int]:
        """
        Convert the first A* step toward `goal` into a game action.

        Actions: 0=FORWARD, 1=BACKWARD, 2=LEFT(turn), 3=RIGHT(turn), 4=STAY, 5=PLACE_BOMB
        Returns None if already at goal or path is empty.
        """
        path = self.astar(pos, goal)
        if path is None or len(path) < 2:
            return None

        nx, ny = path[1]
        dx = nx - pos[0]
        dy = ny - pos[1]

        # Determine required world direction
        if   dx ==  1: req_dir = 0  # RIGHT (east)
        elif dy ==  1: req_dir = 1  # DOWN  (south)
        elif dx == -1: req_dir = 2  # LEFT  (west)
        else:          req_dir = 3  # UP    (north)

        diff = (req_dir - direction) % 4
        if   diff == 0: return 0   # FORWARD
        elif diff == 2: return 1   # BACKWARD
        elif diff == 1: return 3   # turn RIGHT (rotation, no movement)
        else:           return 2   # turn LEFT  (rotation, no movement)

    # ─────────────────────────────────────────────────────────────────────────
    # Spatial queries
    # ─────────────────────────────────────────────────────────────────────────

    def nearest_known_tile(
        self,
        agent_pos: tuple[int, int],
        tile_type: TileState,
    ) -> Optional[tuple[int, int]]:
        """Find nearest known tile of given type by Manhattan distance."""
        if tile_type == TileState.RESOURCE:
            candidates = self.known_resources
        elif tile_type == TileState.MISSION:
            candidates = self.known_missions
        elif tile_type == TileState.RECON:
            candidates = self.known_recons
        else:
            return None

        if not candidates:
            return None

        ax, ay = agent_pos
        return min(candidates, key=lambda p: abs(p[0] - ax) + abs(p[1] - ay))

    def nearest_frontier(
        self, agent_pos: tuple[int, int]
    ) -> Optional[tuple[int, int]]:
        """
        Nearest unexplored cell that borders at least one explored cell.
        Uses Manhattan distance as the ranking metric (cheap, good enough).
        """
        ax, ay = agent_pos
        best: Optional[tuple[int, int]] = None
        best_d = 10**9

        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if self.cell_seen[x, y]:
                    continue
                # Must border at least one seen cell
                for d in range(4):
                    nx2, ny2 = x + WALL_DX[d], y + WALL_DY[d]
                    if 0 <= nx2 < self.grid_size and 0 <= ny2 < self.grid_size:
                        if self.cell_seen[nx2, ny2]:
                            dist = abs(x - ax) + abs(y - ay)
                            if dist < best_d:
                                best_d = dist
                                best = (x, y)
                            break

        return best

    def bfs_distances(self, start: tuple[int, int]) -> dict[tuple[int, int], int]:
        """
        BFS distances from *start* to every reachable cell on the belief map.

        More accurate than Manhattan when walls are known — A* to every frontier
        cell individually would be O(F × N log N); BFS is O(N) for the whole map.
        Unknown cells are optimistically treated as passable (same policy as A*).
        """
        dist: dict[tuple[int, int], int] = {start: 0}
        queue: deque = deque([start])
        while queue:
            cx, cy = queue.popleft()
            for d in range(4):
                if self.is_passable(cx, cy, d):
                    nb = (cx + WALL_DX[d], cy + WALL_DY[d])
                    if nb not in dist:
                        dist[nb] = dist[(cx, cy)] + 1
                        queue.append(nb)
        return dist

    def center_biased_frontier(
        self,
        agent_pos: tuple[int, int],
        max_dist_from_base: Optional[float] = None,
        danger_alpha: float = 0.0,
        agent_dists: Optional[dict] = None,
    ) -> Optional[tuple[int, int]]:
        """
        Best frontier cell using BFS (not Manhattan) for path-accurate distances,
        with a quadrant-aware bonus that pulls the agent into less-explored
        sectors of the map.

        Scoring:
          -0.5 × BFS_dist_from_base               (primary: don't stray from base)
          -0.2 × BFS_dist_from_agent              (secondary: prefer nearby cells)
          +3.0 × (1 - quadrant_explored_fraction) (push toward unmapped sectors)
          -danger_alpha × (frontier_danger + 0.5 × return_danger)
                                                  (avoid high-enemy-prob frontiers)

        Parameters
        ----------
        max_dist_from_base : float | None
            When set, only frontier cells reachable from the ally base within
            this many BFS steps are considered.  Prevents the agent from
            committing to far-side exploration during the tethered opening phase.
            Falls back to unrestricted search if no frontier exists within radius.
        danger_alpha : float
            Weight of the danger term.  0 = danger-blind (default).
            Caller passes a time-varying value: 5 / 10 / 20.
        """
        g      = self.grid_size
        half   = g // 2
        base   = self.ally_base_pos or (half, half)

        # BFS from agent — use pre-computed if caller already has it
        if agent_dists is None:
            agent_dists = self.bfs_distances(agent_pos)

        # BFS from ally base — use episode-level cache (base never moves)
        base_dists = self.get_base_dists() or self.bfs_distances(base)

        # Per-quadrant explored fraction.  Unexplored quadrants get a bonus so
        # the bot ventures across all sectors rather than oscillating in one.
        q_explored = np.zeros(4, dtype=np.float32)
        for qx in range(2):
            for qy in range(2):
                x0, x1 = qx * half, (qx + 1) * half
                y0, y1 = qy * half, (qy + 1) * half
                q_explored[qx * 2 + qy] = float(np.mean(self.cell_seen[x0:x1, y0:y1]))

        best: Optional[tuple[int, int]] = None
        best_score = float("-inf")

        bx, by = base

        for x in range(g):
            for y in range(g):
                if self.cell_seen[x, y]:
                    continue
                # Must border at least one explored cell
                is_frontier = False
                for d in range(4):
                    nx2, ny2 = x + WALL_DX[d], y + WALL_DY[d]
                    if 0 <= nx2 < g and 0 <= ny2 < g and self.cell_seen[nx2, ny2]:
                        is_frontier = True
                        break
                if not is_frontier:
                    continue

                # Safe-zone filter: skip frontiers the base can't reach in time
                d_base = base_dists.get((x, y), float("inf"))
                if max_dist_from_base is not None and d_base > max_dist_from_base:
                    continue

                d_agent = agent_dists.get((x, y), abs(x - agent_pos[0]) + abs(y - agent_pos[1]))

                # Quadrant bonus: prefer frontiers in less-explored sectors
                qx_idx = 0 if x < half else 1
                qy_idx = 0 if y < half else 1
                q_idx  = qx_idx * 2 + qy_idx
                quadrant_bonus = 3.0 * (1.0 - q_explored[q_idx])

                score = -0.5 * d_base - 0.2 * d_agent + quadrant_bonus

                # Danger penalty (only computed when alpha > 0 — avoids work in early game)
                if danger_alpha > 0.0:
                    # Frontier local danger: mean enemy_prob in 5×5 window at target
                    r0 = max(0, x - 2); r1 = min(g, x + 3)
                    c0 = max(0, y - 2); c1 = min(g, y + 3)
                    frontier_danger = float(np.mean(self.enemy_prob[r0:r1, c0:c1]))

                    # Return path danger: interpolate ~5 points along the straight line
                    # from frontier back to base as a cheap proxy for the return route.
                    n_samples = 5
                    return_danger = 0.0
                    for t in range(1, n_samples + 1):
                        px = int(round(x + (bx - x) * t / n_samples))
                        py = int(round(y + (by - y) * t / n_samples))
                        px = max(0, min(g - 1, px))
                        py = max(0, min(g - 1, py))
                        return_danger += float(self.enemy_prob[px, py])
                    return_danger /= n_samples

                    score -= danger_alpha * (frontier_danger + 0.5 * return_danger)

                if score > best_score:
                    best_score = score
                    best = (x, y)

        # If the safe zone is exhausted, fall back to full-map search
        if best is None and max_dist_from_base is not None:
            return self.center_biased_frontier(
                agent_pos,
                max_dist_from_base=None,
                danger_alpha=danger_alpha,
            )

        return best

    def enemy_in_base_viewcone(self, obs: dict) -> bool:
        """Return True if an enemy agent is visible in the ally-base viewcone."""
        bvc = obs.get("base_viewcone")
        if bvc is None:
            return False
        bvc = np.asarray(bvc, dtype=np.float32)
        if bvc.ndim < 3:
            return False
        return bool(np.any(bvc[..., CH_ENEMY_AGENT] > 0.5))

    def estimate_enemy_base(self) -> tuple[int, int]:
        """
        Estimate enemy base via 180° rotational symmetry.
        For N-team games the map has N-fold symmetry; for 2-team it's 180°.
        """
        if self.enemy_base_pos is not None:
            return self.enemy_base_pos
        if self.ally_base_pos is None:
            return (self.grid_size - 1, self.grid_size - 1)
        cx = (self.grid_size - 1) / 2.0
        cy = (self.grid_size - 1) / 2.0
        bx, by = self.ally_base_pos
        ex = int(round(2 * cx - bx))
        ey = int(round(2 * cy - by))
        ex = max(0, min(self.grid_size - 1, ex))
        ey = max(0, min(self.grid_size - 1, ey))
        return (ex, ey)

    def explored_fraction(self) -> float:
        return float(np.mean(self.cell_seen))

    def get_base_dists(self) -> dict[tuple[int, int], int]:
        """BFS distances from ally base — computed once per episode and cached."""
        if not self._base_dists and self.ally_base_pos is not None:
            self._base_dists = self.bfs_distances(self.ally_base_pos)
        return self._base_dists

    def blast_hits(
        self,
        agent_pos: tuple[int, int],
        target: tuple[int, int],
        blast_radius: int = 2,
    ) -> bool:
        """
        True if a bomb placed at agent_pos would definitely hit target.

        Traces each of the 4 cardinal rays from agent_pos up to blast_radius
        cells.  A ray reaches target if it arrives at target's cell without
        encountering a confirmed wall edge first.  Unknown edges are treated as
        passable (conservative — we only decline when a wall is *confirmed*).
        """
        ax, ay = agent_pos
        tx, ty = target
        for d in range(4):
            cx, cy = ax, ay
            for _ in range(blast_radius):
                if self.walls_known[cx, cy, d] and self.walls_present[cx, cy, d]:
                    break   # confirmed wall — this ray is blocked
                cx += WALL_DX[d]
                cy += WALL_DY[d]
                if not (0 <= cx < self.grid_size and 0 <= cy < self.grid_size):
                    break
                if (cx, cy) == (tx, ty):
                    return True
        return False

