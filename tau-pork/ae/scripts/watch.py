"""
watch.py — Live or recorded playback of an AEManager episode.

Customise which bot fills slot 0 (`--our`) and the five enemy slots
(`--enemies`) — same convention as test_ae_local.py.

Usage
-----
    # Live window (pygame), default new vs random
    python -m scripts.watch

    # Record to mp4, watch the new bot fight 5 old bots
    python -m scripts.watch --our new --enemies old --replay-dir replays

    # The experimental fork (ae_manager_new.py) vs the current best
    python -m scripts.watch --our newer --enemies new

    # 6 AE bots playing each other (mirrors the legacy --ae flag)
    python -m scripts.watch --our new --enemies new --replay-dir replays

    # Multiple episodes, novice map
    python -m scripts.watch --our new --enemies old --episodes 3 --novice
"""

from __future__ import annotations

import argparse

from til_environment import bomberman_env
from til_environment.config import default_config

from ae_manager     import AEManager as AEManagerNew
from ae_manager_new import AEManager as AEManagerNewer
from ae_manager_old import AEManager as AEManagerOld
from ae_manager_gemini import AEManager as AEManagerGemini


def _make_bot(kind: str):
    """Instantiate a bot of the requested kind, or return None for random."""
    if kind == "new":
        return AEManagerNew()
    if kind == "newer":
        return AEManagerNewer()
    if kind == "gemini":
        return AEManagerGemini()
    if kind == "old":
        return AEManagerOld()
    return None  # random


def run(
    novice: bool, replay_dir: str | None, episodes: int,
    our_kind: str, enemy_kind: str, fps: int,
) -> None:
    cfg = default_config()
    cfg.env.novice = novice
    cfg.env.render_mode = "rgb_array" if replay_dir else "human"
    cfg.renderer.replay_dir = replay_dir
    cfg.renderer.render_fps = fps

    env = bomberman_env.basic_env(env_wrappers=[], cfg=cfg)
    our_agent = env.possible_agents[0]
    cumulative = {a: 0.0 for a in env.possible_agents}

    # Slot 0 is ours; the rest are enemies.
    bots: dict[str, object | None] = {our_agent: _make_bot(our_kind)}
    for a in env.possible_agents:
        if a != our_agent:
            bots[a] = _make_bot(enemy_kind)

    print(f"our={our_kind}  enemies={enemy_kind}  novice={novice}  episodes={episodes}")

    for ep in range(episodes):
        env.reset()
        for bot in bots.values():
            if bot is not None:
                bot.__init__()
        ep_rewards = {a: 0.0 for a in env.possible_agents}

        for agent in env.agent_iter():
            observation, _r, termination, truncation, _info = env.last()
            for a in env.agents:
                ep_rewards[a] += env.rewards[a]

            if termination or truncation:
                action = None
            else:
                bot = bots.get(agent)
                if bot is not None:
                    action = bot.ae(observation)
                else:
                    action = env.action_space(agent).sample()

            env.step(action)

        for a, r in ep_rewards.items():
            cumulative[a] += r
        print(f"episode {ep + 1}/{episodes}: agent reward = {ep_rewards[our_agent]:.1f}")

    env.close()
    print(f"\ntotal reward over {episodes} episodes: {cumulative[our_agent]:.1f}")
    print(f"mean per-episode: {cumulative[our_agent] / episodes:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch / record an AEManager episode.")
    parser.add_argument("--our", choices=["new", "newer", "old", "random", "gemini"],
                        default="new",
                        help="Bot for slot 0 (default: new). "
                             "'newer' = ae_manager_new.py (experimental fork).")
    parser.add_argument("--enemies", choices=["new", "newer", "old", "random", "gemini"],
                        default="random",
                        help="Bot for the other 5 slots (default: random).")
    parser.add_argument("--novice", action="store_true", help="Fixed map (seed=19).")
    parser.add_argument("--replay-dir", type=str, default='replays',
                        help="If set, record mp4s here instead of opening a window.")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run.")
    parser.add_argument("--fps", type=int, default=30,
                        help="Render FPS for replay video (lower = slower playback).")
    args = parser.parse_args()

    run(novice=args.novice, replay_dir=args.replay_dir, episodes=args.episodes,
        our_kind=args.our, enemy_kind=args.enemies, fps=args.fps)
