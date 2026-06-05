with open("ae_manager_new.py", "r") as f:
    content = f.read()

# Feature 1
content = content.replace(
'''        # Bombs landed on each known base; stop stacking when ≥ _BOMBS_TO_KILL_BASE.
        self._base_bomb_counts: dict[tuple[int, int], int] = {}''',
'''        # Bombs active on each known base; stop stacking when ≥ _BOMBS_TO_KILL_BASE.
        self._base_bombs_active: list[tuple[tuple[int, int], int]] = []'''
)

content = content.replace(
'''        if self.bsm.walls_known.size == 0:
            self.bsm.update_state(obs)''',
'''        if self.bsm.walls_known.size == 0:
            self.bsm.update_state(obs)

        # Clear expired active base bombs
        self._base_bombs_active = [
            (b, exp) for b, exp in getattr(self, "_base_bombs_active", [])
            if exp > step
        ]'''
)

content = content.replace(
'''            if final == PLACE_BOMB:
                self._base_bomb_counts[base_to_count] = (
                    self._base_bomb_counts.get(base_to_count, 0) + 1
                )
                self._record_bomb(agent_pos, step)''',
'''            if final == PLACE_BOMB:
                self._record_bomb(agent_pos, step)
                if base_to_count is not None:
                    self._base_bombs_active.append((base_to_count, step + _BOMB_TIMER + 1))'''
)

content = content.replace(
'''            hits = self._base_bomb_counts.get(base, 0)
            if hits >= _BOMBS_TO_KILL_BASE:''',
'''            hits = sum(1 for b, _ in getattr(self, "_base_bombs_active", []) if b == base)
            if hits >= _BOMBS_TO_KILL_BASE:'''
)

content = content.replace(
'''        target_base_hits = (
            self._base_bomb_counts.get(self.target_base, 0)
            if self.target_base else 0
        )''',
'''        target_base_hits = (
            sum(1 for b, _ in getattr(self, "_base_bombs_active", []) if b == self.target_base)
            if self.target_base else 0
        )'''
)

content = content.replace(
'''                self._base_bomb_counts.pop(base, None)''',
'''                self._base_bombs_active = [(b, exp) for b, exp in getattr(self, "_base_bombs_active", []) if b != base]'''
)

# Feature 2
content = content.replace(
'''            if team_bombs >= 5:
                # High supply: bomb even if enemy can JUST escape playing perfectly.
                if min_safe >= _BOMB_TIMER:
                    return PLACE_BOMB
            else:
                # Low supply: only when enemy strictly cannot reach safety in time.
                if min_safe > _BOMB_TIMER:
                    return PLACE_BOMB''',
'''            if team_bombs >= 3:
                # High supply: bomb even if enemy can JUST escape playing perfectly.
                if min_safe >= _BOMB_TIMER:
                    return PLACE_BOMB
            else:
                # Low supply: only when enemy strictly cannot reach safety in time.
                if min_safe > _BOMB_TIMER:
                    return PLACE_BOMB'''
)

# Feature 3
farm_wall_logic = '''            return PLACE_BOMB
        return None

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
            
        return None'''
content = content.replace(
'''            return PLACE_BOMB
        return None''',
farm_wall_logic,
1
)

farm_call = '''            if wall_action is None and not burst_mode:
                wall_action = self._maybe_wall_bomb(
                    agent_pos, agent_dir, target, team_bombs, raw_mask
                )
            if wall_action is None and not burst_mode:
                wall_action = self._maybe_bomb_wall_for_farm(
                    agent_pos, target, team_bombs, raw_mask
                )'''

content = content.replace(
'''            if wall_action is None and not burst_mode:
                wall_action = self._maybe_wall_bomb(
                    agent_pos, agent_dir, target, team_bombs, raw_mask
                )''',
farm_call
)

with open("ae_manager_fall.py", "w") as f:
    f.write(content)
print("Patched successfully to ae_manager_fall.py")
