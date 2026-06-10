"""Bomb timing diagnostic — verifies observed timer vs actual detonation.

Runs a minimal game with basic_env, has one agent PLACE_BOMB at step 0,
then all agents STAY. Logs engine timer, viewcone timer, and detonation.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from til_environment.bomberman_env import basic_env
from til_environment.config import default_config
from til_environment.entities.dynamic import Bomb


def run():
    config = default_config()
    config.env.render_mode = None
    config.renderer.replay_dir = None

    env = basic_env(cfg=config, env_wrappers=[])
    env.reset(seed=42)

    bomber = env.possible_agents[0]
    print(f"Config bomb timer: {config.entities.bomb.timer}")
    print(f"Bomber: {bomber}")
    print()

    game_step = -1
    bomb_placed = False
    prev_game_step = -1

    for agent in env.agent_iter():
        obs, reward, termination, truncation, info = env.last()

        if termination or truncation:
            env.step(None)
            continue

        current_step = env.unwrapped.num_moves
        if current_step != prev_game_step:
            prev_game_step = current_step
            game_step += 1

            if game_step > 0:
                # Print engine state AFTER all agents acted last step
                inner = env.unwrapped
                active_bombs = [e for e in inner.dynamics.registry.query().type(Bomb) if e.alive]
                for b in active_bombs:
                    print(f"  Engine: timer={b.timer}, expired={b.expired}")
                if inner.dynamics.last_explosions:
                    for exp in inner.dynamics.last_explosions:
                        print(f"  *** EXPLOSION at {list(exp['origin'])}")
                if not active_bombs and bomb_placed:
                    print("  Bomb detonated and removed.")
                    break

            print(f"--- Game step {game_step} (env.num_moves={current_step}) ---")

        # Only bomber places bomb at first opportunity
        if agent == bomber and not bomb_placed:
            action = 5  # PLACE_BOMB
            bomb_placed = True
            print(f"  {agent}: PLACE_BOMB")
        else:
            action = 4  # STAY

        # Check viewcone for bomb timer BEFORE acting
        if agent == bomber and obs is not None:
            vc = np.asarray(obs.get("agent_viewcone", np.array([])), dtype=np.float32)
            if vc.size > 0:
                from til_environment.observation import ViewChannel
                ally_ch = ViewChannel.ALLY_BOMB.value
                ally_t_ch = ViewChannel.ALLY_BOMB_TIMER.value
                enemy_ch = ViewChannel.ENEMY_BOMB.value
                enemy_t_ch = ViewChannel.ENEMY_BOMB_TIMER.value
                for r in range(vc.shape[0]):
                    for c in range(vc.shape[1]):
                        if vc[r, c, ally_ch] > 0.5:
                            print(f"  Viewcone: ALLY bomb, timer={float(vc[r,c,ally_t_ch])}")
                        if vc[r, c, enemy_ch] > 0.5:
                            print(f"  Viewcone: ENEMY bomb, timer={float(vc[r,c,enemy_t_ch])}")

        env.step(action)

        if game_step >= 7:
            break

    env.close()
    print()
    print("=== CONCLUSION ===")
    print("Step order: Place → Move → Detonate → Damage → Upkeep(tick) → Observe")
    print("When agent observes timer=T, bomb detonates T+1 steps later.")
    print("Agent has T+1 movement actions before damage is applied.")
    print("(Because movement phase runs BEFORE detonation phase.)")


if __name__ == "__main__":
    run()
