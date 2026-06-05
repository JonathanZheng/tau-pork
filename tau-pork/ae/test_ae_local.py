"""
test_ae_local.py — Local A/B test for new vs old AEManager.

Recommended pattern for clean A/B (same enemies + same seeds):
    python test_ae_local.py --our new --enemies old --seed 0
    python test_ae_local.py --our old --enemies old --seed 0
    # Compare the two `our agent total` lines — higher wins.

Other usage:
    python test_ae_local.py                              # new vs random
    python test_ae_local.py --our new --enemies old      # 1 new vs 5 old
    python test_ae_local.py --our old --enemies new      # 1 old vs 5 new
    python test_ae_local.py --our old --enemies old --novice
"""

import argparse
import os

from dotenv import load_dotenv
from til_environment import bomberman_env
from til_environment.config import default_config
from tqdm import tqdm, trange

from ae_manager import AEManager as AEManagerNew
from ae_manager_new import AEManager as AEManagerNewer
from ae_manager_old import AEManager as AEManagerOld
from ae_manager_gemini import AEManager as AEManagerGemini
from ae_manager_f1 import AEManager as AEManagerF1
from ae_manager_f2 import AEManager as AEManagerF2
from ae_manager_f3 import AEManager as AEManagerF3
from ae_manager_fall import AEManager as AEManagerFAll
from ae_manager_f12 import AEManager as AEManagerF12
from ae_manager_f13 import AEManager as AEManagerF13
from ae_manager_f23 import AEManager as AEManagerF23

load_dotenv()
TEAM_TRACK = os.getenv("TEAM_TRACK")

NUM_ROUNDS = 50
MAX_SCORE = 1000


def _make_bot(kind: str, num_teams: int = 6):
    """Instantiate a bot of the requested kind, or return None for random.
    `num_teams` is threaded through to bots that accept it (new, newer); old
    keeps its frozen no-arg constructor and ignores it."""
    if kind == "new":
        return AEManagerNew(num_teams=num_teams)
    if kind == "newer":
        return AEManagerNewer(num_teams=num_teams)
    if kind == "gemini":
        return AEManagerGemini(num_teams=num_teams)
    if kind == "old":
        return AEManagerOld()
    if kind == "f1":
        return AEManagerF1(num_teams=num_teams)
    if kind == "f2":
        return AEManagerF2(num_teams=num_teams)
    if kind == "f3":
        return AEManagerF3(num_teams=num_teams)
    if kind == "fall":
        return AEManagerFAll(num_teams=num_teams)
    if kind == "f12":
        return AEManagerF12(num_teams=num_teams)
    if kind == "f13":
        return AEManagerF13(num_teams=num_teams)
    if kind == "f23":
        return AEManagerF23(num_teams=num_teams)
    return None  # random


def main(novice: bool, our_kind: str, enemy_kind: str, seed: int | None,
         rounds: int = NUM_ROUNDS,
         grid_size: int | None = None,
         num_teams: int | None = None,
         num_iters: int | None = None) -> None:
    config = default_config()
    config.env.novice = novice
    if grid_size is not None:
        config.env.grid_size = grid_size
    if num_teams is not None:
        config.env.num_teams = num_teams
    if num_iters is not None:
        config.env.num_iters = num_iters
    env = bomberman_env.basic_env(env_wrappers=[], cfg=config)
    our_agent_id = env.possible_agents[0]
    rewards = {agent: 0 for agent in env.possible_agents}

    # Build a bot per agent slot. None = random opponent.
    effective_teams = num_teams if num_teams is not None else 6
    bots = {our_agent_id: _make_bot(our_kind, num_teams=effective_teams)}
    for agent in env.possible_agents:
        if agent == our_agent_id:
            continue
        bots[agent] = _make_bot(enemy_kind, num_teams=effective_teams)

    seed_str = "random" if seed is None else f"base={seed}"
    print(f"our={our_kind}  enemies={enemy_kind}  novice={novice}  "
          f"rounds={rounds}  seed={seed_str}")

    for i in trange(rounds):
        print("Round", i + 1)
        # Per-episode seed: same sequence across runs → directly comparable.
        ep_seed = None if seed is None else seed + i
        env.reset(seed=ep_seed)
        for bot in bots.values():
            if bot is not None:
                bot.__init__()

        for agent in tqdm(env.agent_iter(), total=1200, leave=False):
            observation, _reward, termination, truncation, _info = env.last()

            for a in env.agents:
                rewards[a] += env.rewards[a]

            if termination or truncation:
                action = None
            else:
                bot = bots.get(agent)
                if bot is not None:
                    action = bot.ae(observation)
                else:
                    action = env.action_space(agent).sample()

            env.step(action)

    env.close()

    our_total = rewards[our_agent_id]
    print(f"\n=== results over {rounds} rounds ===")
    print(f"our agent ({our_kind:>6}):  total={our_total:>8.1f}  "
          f"mean/ep={our_total / rounds:>7.1f}  "
          f"score={our_total / rounds / MAX_SCORE:.3f}")

    if enemy_kind != "random":
        enemy_totals = [rewards[a] for a in env.possible_agents if a != our_agent_id]
        e_mean = sum(enemy_totals) / len(enemy_totals)
        e_best = max(enemy_totals)
        e_worst = min(enemy_totals)
        print(f"enemies   ({enemy_kind:>6}):  mean={e_mean:>8.1f}  "
              f"best={e_best:>7.1f}  worst={e_worst:>7.1f}  "
              f"mean_score={e_mean / rounds / MAX_SCORE:.3f}")
        print(
            "\nNOTE: our_total vs enemy_mean is NOT a clean A/B because slot 0 has\n"
            "      positional bias. For a real comparison, rerun with --our flipped\n"
            "      and the SAME --enemies and --seed; compare our_total across runs."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A/B test new vs old AEManager.")
    parser.add_argument(
        "--our",
        choices=["new", "newer", "old", "gemini", "f1", "f2", "f3", "fall", "f12", "f13", "f23"],
        default="new",
        help="Which AEManager to use for our agent (default: new). "
             "'newer' = ae_manager_new.py, the experimental fork.",
    )
    parser.add_argument(
        "--enemies",
        choices=["new", "newer", "old", "random", "gemini", "f1", "f2", "f3", "fall", "f12", "f13", "f23"],
        default="random",
        help="What the 5 enemy agents use (default: random).",
    )
    parser.add_argument(
        "--novice",
        action="store_true",
        help="Force novice map regardless of TEAM_TRACK env var.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base seed; episode i uses seed+i. Set to make new-vs-old runs face "
             "the SAME map sequence and enemy actions for direct comparison.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=NUM_ROUNDS,
        help=f"Number of episodes to run (default {NUM_ROUNDS}).",
    )
    parser.add_argument(
        "--grid", type=int, default=None,
        help="Grid size override (default: env default, 16).",
    )
    parser.add_argument(
        "--teams", type=int, default=None,
        help="Number of teams/agents override (default: env default, 6).",
    )
    parser.add_argument(
        "--iters", type=int, default=None,
        help="Max steps per episode override (default: env default, 200).",
    )
    args = parser.parse_args()

    is_novice = args.novice or (TEAM_TRACK == "novice")
    main(
        novice=is_novice,
        our_kind=args.our,
        enemy_kind=args.enemies,
        seed=args.seed,
        rounds=args.rounds,
        grid_size=args.grid,
        num_teams=args.teams,
        num_iters=args.iters,
    )
