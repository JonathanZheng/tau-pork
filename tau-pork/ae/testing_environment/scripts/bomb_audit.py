"""Bomb tracking audit — measures how often the agent is hit by known bombs.

Runs the deepseek bot in isolation vs 5 random enemies, logging every bomb
event to detect BSM timer tracking errors and dodge failures.

Usage:
    python3.12 scripts/bomb_audit.py --rounds 50 --seed 0

Output:
    - Per-episode summary of bomb sightings, detonations, and damage from known bombs.
    - Aggregated stats on how often the agent is hit by bombs it was tracking.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict

import numpy as np
from tqdm import tqdm

sys.path.insert(0, ".")

from til_environment import bomberman_env
from til_environment.config import default_config
from til_environment.helpers import supercover_line
from ae_manager_deepseek import AEManager


# ── blast cell helper (BFS to find all cells within Chebyshev 2 with LOS) ──
def _bsm_los(ox, oy, tx, ty, walls_known, walls_present, grid_size=16):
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
            h_blocked = (walls_known[cx, cy, h_dir] and walls_present[cx, cy, h_dir]) or (walls_known[nx, cy, v_dir] and walls_present[nx, cy, v_dir])
            v_blocked = (walls_known[cx, cy, v_dir] and walls_present[cx, cy, v_dir]) or (walls_known[cx, ny, h_dir] and walls_present[cx, ny, h_dir])
            if h_blocked and v_blocked:
                return False
        else:
            d_val = 0 if dx == 1 else 1 if dy == 1 else 2 if dx == -1 else 3
            if walls_known[cx, cy, d_val] and walls_present[cx, cy, d_val]:
                return False
    return True


def blast_cells_from(pos, walls_known, walls_present, grid_size=16, blast_radius=2):
    px, py = pos
    cells = {pos}
    for tx in range(max(0, px - blast_radius), min(grid_size, px + blast_radius + 1)):
        for ty in range(max(0, py - blast_radius), min(grid_size, py + blast_radius + 1)):
            if (tx, ty) == pos:
                continue
            if max(abs(tx - px), abs(ty - py)) <= blast_radius:
                if _bsm_los(px, py, tx, ty, walls_known, walls_present, grid_size):
                    cells.add((tx, ty))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--our", choices=["deepseek", "claudev4", "claudev3"], default="deepseek")
    args = ap.parse_args()

    config = default_config()
    config.env.novice = False
    env = bomberman_env.basic_env(env_wrappers=[], cfg=config)

    our_agent_id = env.possible_agents[0]

    # Aggregate stats
    total_steps = 0
    total_damage_events = 0
    damage_from_known_bomb = 0   # damaged while tracking the bomb in BSM
    damage_from_unknown_bomb = 0  # damaged by bomb NOT in BSM
    dodge_failures = 0  # was in blast of known bomb with enough time but didn't escape
    bomb_seen_events = 0  # total bomb sighting events
    bsm_timer_errors = 0  # BSM predicted wrong detonation time
    steps_in_bloom = 0  # steps where agent stood in any blast zone
    steps_in_known_blast = 0  # steps in blast of a BSM-tracked bomb

    our_bot_cls = {"deepseek": AEManager}.get(args.our, AEManager)
    if args.our == "claudev4":
        from ae_manager_claudev4 import AEManager as AEManagerV4
        our_bot_cls = AEManagerV4
    elif args.our == "claudev3":
        from ae_manager_claudev3 import AEManager as AEManagerV3
        our_bot_cls = AEManagerV3

    print(f"Auditing {args.our} — {args.rounds} rounds, seed={args.seed}")
    print(f"{'round':>6} {'step':>5} {'event':>15} {'bsm_t':>6} {'engine_t':>8} {'effect_t':>9} {'esc_dist':>8} {'in_blast':>8}")
    print("-" * 80)

    for ep in range(args.rounds):
        ep_seed = args.seed + ep
        env.reset(seed=ep_seed)
        bot = our_bot_cls(num_teams=6)

        prev_hp = 100.0
        prev_bombs: dict[tuple[int, int], int] = {}  # BSM enemy_bombs from previous step (we'll track manually)

        for agent in tqdm(env.agent_iter(), total=1200, leave=False):
            obs, _reward, termination, truncation, _info = env.last()

            if termination or truncation:
                env.step(None)
                continue

            if agent != our_agent_id:
                env.step(env.action_space(agent).sample())
                continue

            # --- OUR AGENT's turn ---
            step = int(obs.get("step", 0))
            total_steps += 1

            # Get current HP before action
            hp = float(np.ravel(obs.get("health", np.array([100.0])))[0])

            # Query BSM state BEFORE ae() call
            bsm_bombs_before = dict(bot.bsm.enemy_bombs)
            walls_known = bot.bsm.walls_known
            walls_present = bot.bsm.walls_present

            # Compute all blast zones from BSM-tracked bombs
            all_blast: set[tuple[int, int]] = set()
            for bpos, btimer in bsm_bombs_before.items():
                all_blast |= blast_cells_from(bpos, walls_known, walls_present)

            agent_pos = (int(obs["location"][0]), int(obs["location"][1]))

            # Check if agent is currently in blast of a known bomb
            in_known_blast = agent_pos in all_blast
            if in_known_blast:
                steps_in_known_blast += 1
            if agent_pos in all_blast:
                steps_in_bloom += 1

            # Execute ae()
            action = bot.ae(obs)

            # Get the env state BEFORE step (engine bomb timers)
            inner = env.unwrapped
            from til_environment.entities.dynamic import Bomb
            engine_bombs: dict[tuple[int, int], int] = {}
            for e in inner.dynamics.registry.query().type(Bomb):
                if e.alive and e.team != 0:  # enemy bombs
                    bpos = (int(e.position[0]), int(e.position[1]))
                    engine_bombs[bpos] = e.timer

            env.step(action)

            # Check if we took damage
            new_hp = 100.0
            for a in env.agents:
                if a == our_agent_id:
                    new_obs = env.observe(a)
                    new_hp = float(np.ravel(new_obs.get("health", np.array([100.0])))[0])
                    break
            hp_delta = new_hp - hp
            if hp_delta < -0.01:
                total_damage_events += 1
                # Find which bomb caused damage by checking which engine bombs detonated
                for bpos, btimer in bsm_bombs_before.items():
                    blast = blast_cells_from(bpos, walls_known, walls_present)
                    if agent_pos in blast:
                        damage_from_known_bomb += 1
                        esc = _escape_dist_simple(agent_pos, blast, walls_known, walls_present)
                        confirmed = bpos in bot._confirmed_planted
                        eff_t = (btimer + 1) if confirmed else max(1, btimer)
                        print(f"{ep:>6} {step:>5} {'DAMAGE_KNOWN':>15} {btimer:>6} {engine_bombs.get(bpos, '?'):>8} {eff_t:>9} {esc:>8} {'YES':>8}")
                        break
                else:
                    damage_from_unknown_bomb += 1
                    print(f"{ep:>6} {step:>5} {'DAMAGE_UNKNOWN':>15}")

            # Track bomb sightings
            for bpos, btimer in bsm_bombs_before.items():
                if bpos not in prev_bombs:
                    bomb_seen_events += 1
            prev_bombs = bsm_bombs_before

        bot.__init__()  # reset for next episode

    env.close()

    print()
    print("=" * 60)
    print("BOMB TRACKING AUDIT RESULTS")
    print("=" * 60)
    print(f"  Rounds:              {args.rounds}")
    print(f"  Total agent steps:   {total_steps}")
    print(f"  Bomb sightings:      {bomb_seen_events}")
    print(f"  Total damage events: {total_damage_events}")
    print(f"  Damage from known bombs:       {damage_from_known_bomb} ({damage_from_known_bomb/max(total_damage_events,1)*100:.1f}%)")
    print(f"  Damage from unknown bombs:     {damage_from_unknown_bomb} ({damage_from_unknown_bomb/max(total_damage_events,1)*100:.1f}%)")
    print(f"  Steps in any blast zone:       {steps_in_bloom}")
    print(f"  Steps in KNOWN blast zone:     {steps_in_known_blast}")
    if steps_in_known_blast > 0:
        print(f"  Damage rate (in known blast):  {damage_from_known_bomb/steps_in_known_blast*100:.1f}%")


def _escape_dist_simple(pos, blast, walls_known, walls_present, grid_size=16):
    """BFS from pos to nearest cell NOT in blast (simple version)."""
    if pos not in blast:
        return 0
    visited = {pos}
    frontier = [pos]
    for dist in range(1, grid_size * 2):
        next_f = []
        for cx, cy in frontier:
            for d in range(4):
                dx_vals = [1, 0, -1, 0]
                dy_vals = [0, 1, 0, -1]
                if walls_known[cx, cy, d] and walls_present[cx, cy, d]:
                    continue
                nx, ny = cx + dx_vals[d], cy + dy_vals[d]
                if not (0 <= nx < grid_size and 0 <= ny < grid_size):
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


if __name__ == "__main__":
    main()
