"""
microtest.py — Mini-map replay viewer for testing AEManager micro-skills.

Renders a small-map, few-agents game with AEManager controlling every slot,
so the agents pack into a tight space and you can observe their bombing,
dodging, deadlock-breaking and farming behavior up close. Each agent's
per-turn decision is also logged so you can trace which phase fired.

Log format (per turn, one line per agent):
    ep=1 step=42 agent=player_0 pos=(5,7) dir=R bombs=2 frozen=0 hp=0.80
        phase=P3A action=PLACE_BOMB reward=+0.0

phase values:
    init          — pre-game / never decided yet
    P1.frozen     — agent is frozen, forced STAY
    P3A           — bombed an enemy base
    P3A->dodge    — base bomb cancelled by dodge override
    P3B           — bombed a visible enemy
    P3B->dodge    — enemy bomb cancelled by dodge override
    P3C           — placed bomb to break a movement deadlock
    P3C->dodge    — blocker bomb cancelled by dodge override
    P5            — placed a wall-clearing bomb
    P5->dodge     — wall bomb cancelled by dodge override
    P6.move       — normal A* first-step toward target
    P6.evade      — used the enemy-avoiding fallback (0-bomb stuck case)
    P6->dodge     — Phase 6 result overridden by dodge

Caveats
-------
AEManager has _GRID_SIZE = 16 and _NUM_TEAMS = 6 hardcoded. Setting
--grid != 16 or --teams != 6 may produce off-map base predictions; the
agent still bombs/dodges/moves correctly but its initial base targeting
may be inaccurate until it sights a real base. For pristine behavior,
leave --grid 16 and only adjust --teams.

Usage
-----
    # Default: 16×16 grid, 3 AE bots, 200 steps, fps=2, log to logs/microtest.log
    python -m scripts.microtest

    # Tighter map (caveat above), 3 bots
    python -m scripts.microtest --grid 12 --teams 3

    # Custom log location, multiple episodes
    python -m scripts.microtest --episodes 3 --log-file my_run.log
"""

from __future__ import annotations

import argparse
import os
from typing import TextIO

from til_environment import bomberman_env
from til_environment.config import default_config

from ae_manager_gemini import AEManager

_DIR_NAMES = {0: "R", 1: "D", 2: "L", 3: "U"}
_ACTION_NAMES = {
    0: "FORWARD",
    1: "BACKWARD",
    2: "TURN_LEFT",
    3: "TURN_RIGHT",
    4: "STAY",
    5: "PLACE_BOMB",
}


def _log_line(
    ep: int,
    step: int,
    agent_id: str,
    obs: dict,
    phase: str,
    action: int | None,
    reward: float,
) -> str:
    """Format one log line for an agent's turn."""
    if obs is None:
        return f"ep={ep} step={step} agent={agent_id} (no obs)"
    loc = obs.get("location", (0, 0))
    pos = f"({int(loc[0])},{int(loc[1])})"
    direction = int(obs.get("direction", 0))
    dir_name = _DIR_NAMES.get(direction, "?")
    bombs = int(obs.get("team_bombs", 0))
    frozen = int(obs.get("frozen_ticks", 0))
    hp_raw = obs.get("health", 1.0)
    try:
        hp = float(hp_raw if hasattr(hp_raw, "__iter__") is False else hp_raw[0])
    except (TypeError, IndexError):
        hp = float(hp_raw)
    action_name = _ACTION_NAMES.get(action, "NONE") if action is not None else "TERM"
    return (
        f"ep={ep} step={step} agent={agent_id} pos={pos} dir={dir_name} "
        f"bombs={bombs} frozen={frozen} hp={hp:.2f} "
        f"phase={phase} action={action_name} reward={reward:+.2f}"
    )


def run(
    grid_size: int,
    num_teams: int,
    num_iters: int,
    episodes: int,
    replay_dir: str | None,
    fps: int,
    log_path: str,
) -> None:
    cfg = default_config()
    cfg.env.grid_size = grid_size
    cfg.env.num_teams = num_teams
    cfg.env.num_iters = num_iters
    cfg.env.render_mode = "rgb_array" if replay_dir else "human"
    cfg.renderer.replay_dir = replay_dir
    cfg.renderer.render_fps = fps

    env = bomberman_env.basic_env(env_wrappers=[], cfg=cfg)
    bots = {a: AEManager(num_teams=num_teams) for a in env.possible_agents}
    cumulative = {a: 0.0 for a in env.possible_agents}

    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    log_f: TextIO = open(log_path, "w")

    header = (
        f"grid={grid_size}  teams={num_teams}  iters={num_iters}  "
        f"agents={len(env.possible_agents)}  fps={fps}  episodes={episodes}"
    )
    print(header)
    log_f.write(header + "\n")
    log_f.write("=" * 80 + "\n")

    try:
        for ep in range(episodes):
            env.reset()
            for bot in bots.values():
                bot.__init__()
            ep_rewards = {a: 0.0 for a in env.possible_agents}

            ep_banner = f"\n--- episode {ep + 1}/{episodes} ---"
            print(ep_banner)
            log_f.write(ep_banner + "\n")

            for agent in env.agent_iter():
                observation, _reward, termination, truncation, _info = env.last()
                for a in env.agents:
                    ep_rewards[a] += env.rewards[a]

                if termination or truncation:
                    action = None
                    phase = "TERM"
                else:
                    action = bots[agent].ae(observation)
                    phase = bots[agent].last_phase

                step = int(observation.get("step", 0)) if observation else 0
                line = _log_line(
                    ep=ep + 1,
                    step=step,
                    agent_id=agent,
                    obs=observation,
                    phase=phase,
                    action=action,
                    reward=float(env.rewards.get(agent, 0.0)),
                )
                log_f.write(line + "\n")
                log_f.flush()

                env.step(action)

            for a, r in ep_rewards.items():
                cumulative[a] += r
            ep_summary = "ep " + str(ep + 1) + " rewards:  " + "  ".join(
                f"{a}={ep_rewards[a]:>6.1f}" for a in env.possible_agents
            )
            print(ep_summary)
            log_f.write(ep_summary + "\n")

        env.close()
        footer = f"\n=== cumulative over {episodes} episode(s) ==="
        print(footer)
        log_f.write(footer + "\n")
        for a in env.possible_agents:
            line = (
                f"{a}:  total={cumulative[a]:>8.1f}  "
                f"mean/ep={cumulative[a] / episodes:>6.1f}"
            )
            print(line)
            log_f.write(line + "\n")
        print(f"\nFull turn-by-turn log written to: {log_path}")
    finally:
        log_f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mini-map AE micro-skill replay viewer with per-turn logging."
    )
    parser.add_argument(
        "--grid", type=int, default=16,
        help="Grid size (default 16 — leave at 16 for clean agent behavior).",
    )
    parser.add_argument(
        "--teams", type=int, default=3,
        help="Number of teams = number of agents (default 3).",
    )
    parser.add_argument(
        "--iters", type=int, default=200,
        help="Max steps per episode (default 200).",
    )
    parser.add_argument(
        "--episodes", type=int, default=1,
        help="Number of episodes to run (default 1).",
    )
    parser.add_argument(
        "--replay-dir", type=str, default="replays",
        help="Directory to save replay mp4s. Set empty for live window.",
    )
    parser.add_argument(
        "--fps", type=int, default=2,
        help="Replay FPS (lower = easier to step through, default 2).",
    )
    parser.add_argument(
        "--log-file", type=str, default="logs/microtest.log",
        help="Path to write the per-turn log (default logs/microtest.log).",
    )
    args = parser.parse_args()

    replay_dir = args.replay_dir if args.replay_dir else None
    run(
        grid_size=args.grid,
        num_teams=args.teams,
        num_iters=args.iters,
        episodes=args.episodes,
        replay_dir=replay_dir,
        fps=args.fps,
        log_path=args.log_file,
    )
