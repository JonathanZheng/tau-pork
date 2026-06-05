import sys

def create_agent(out_name, f1, f2, f3):
    with open("ae_manager_gemini.py", "r") as f:
        content = f.read()

    # Feature 1: Dynamic Base Bomb Cap
    if f1:
        content = content.replace(
'''            if final == PLACE_BOMB:
                self._base_bomb_counts[base_to_count] = (
                    self._base_bomb_counts.get(base_to_count, 0) + 1
                )
                self._record_bomb(agent_pos, step)''',
'''            if final == PLACE_BOMB:
                self._base_bomb_counts[base_to_count] = (
                    self._base_bomb_counts.get(base_to_count, 0) + 1
                )
                self._record_bomb(agent_pos, step)
                if base_to_count is not None:
                    self._base_bombs_active.append((base_to_count, step + _BOMB_TIMER + 1))'''
        )
        content = content.replace(
'''        # Bombs landed on each known base; stop stacking when ≥ _BOMBS_TO_KILL_BASE.
        self._base_bomb_counts: dict[tuple[int, int], int] = {}''',
'''        # Bombs landed on each known base; stop stacking when ≥ _BOMBS_TO_KILL_BASE.
        self._base_bomb_counts: dict[tuple[int, int], int] = {}
        self._base_bombs_active: list[tuple[tuple[int, int], int]] = []'''
        )
        content = content.replace(
'''    def _apply_bomb_clearance(self, step: int) -> None:
        pass''',
'''    def _apply_bomb_clearance(self, step: int) -> None:
        self._base_bombs_active = [(b, t) for b, t in self._base_bombs_active if t > step]'''
        )
        content = content.replace(
'''        for base in candidates:
            if self._base_bomb_counts.get(base, 0) < _BOMBS_TO_KILL_BASE:
                return PLACE_BOMB, base''',
'''        for base in candidates:
            active_count = sum(1 for b, t in self._base_bombs_active if b == base)
            if active_count < 2:
                return PLACE_BOMB, base'''
        )

    # Feature 2: Aggressive Trapping
    if f2:
        content = content.replace(
'''            if esc <= timer:
                return PLACE_BOMB
        # Team bombs ≥ 5: aggressive trapping
        elif team_bombs >= 5:
            if esc <= timer + 1:
                return PLACE_BOMB''',
'''            if esc <= timer:
                return PLACE_BOMB
        # Team bombs ≥ 3: aggressive trapping
        elif team_bombs >= 3:
            if esc <= timer + 1:
                return PLACE_BOMB'''
        )

    # Feature 3: Farm-Specific Wall Bombing
    if f3:
        farm_call = '''
    def _maybe_bomb_wall_for_farm(
        self,
        agent_pos: tuple[int, int],
        target: tuple[int, int] | None,
        team_bombs: int,
        raw_mask: np.ndarray,
    ) -> int | None:
        """Actively bomb walls blocking missions or resources to farm faster."""
        if (team_bombs < _WALL_BOMB_MIN_BOMBS
                or not raw_mask[PLACE_BOMB]
                or target is None
                or self._bomb_step >= 0):
            return None
            
        if target not in self.bsm.known_missions and target not in self.bsm.known_resources:
            return None

        # Need a through-wall route to the target
        through = self._astar_through_destr(agent_pos, target)
        if not through or len(through) < 2:
            return None
        through_dist = len(through) - 1

        normal = self.bsm.astar(agent_pos, target)
        # If normal path is blocked, or > 4 steps longer than through-wall
        if normal is not None and (len(normal) - 1) - through_dist < 4:
            return None

        nx, ny = through[1]
        ax, ay = agent_pos
        dx, dy = nx - ax, ny - ay
        d_step = _DIR_TO_D.get((dx, dy))
        if d_step is None:
            return None
            
        # Check if there is a destructible in blast range in this direction
        cx, cy = ax, ay
        for _ in range(_BLAST_RADIUS):
            if not (0 <= cx < _GRID_SIZE and 0 <= cy < _GRID_SIZE):
                break
            if self.bsm.walls_known[cx, cy, d_step] and self.bsm.walls_present[cx, cy, d_step]:
                if self.bsm.walls_destr[cx, cy, d_step]:
                    return PLACE_BOMB
                break
            cx += dx; cy += dy
            
        return None
'''
        # Insert before Phase 6 move
        content = content.replace(
'''        # ── Phase 6 — move ───────────────────────────────────────────────────''',
'''        if wall_action is None and not burst_mode:
            wall_action = self._maybe_bomb_wall_for_farm(
                agent_pos, target, team_bombs, raw_mask
            )

        # ── Phase 6 — move ───────────────────────────────────────────────────'''
        )
        # Insert method at the end of class
        content = content.replace(
'''    def _move_toward(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        target: tuple[int, int] | None,
        raw_mask: np.ndarray,
    ) -> int:''',
farm_call + '''
    def _move_toward(
        self,
        agent_pos: tuple[int, int],
        agent_dir: int,
        target: tuple[int, int] | None,
        raw_mask: np.ndarray,
    ) -> int:'''
        )

    with open(out_name, "w") as f:
        f.write(content)
    print(f"Created {out_name} with f1={f1}, f2={f2}, f3={f3}")

create_agent("ae_manager_f12.py", True, True, False)
create_agent("ae_manager_f13.py", True, False, True)
create_agent("ae_manager_f23.py", False, True, True)
