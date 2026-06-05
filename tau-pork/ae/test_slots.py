import argparse
import sys
import numpy as np
from tqdm import tqdm
from til_environment import bomberman_env
from til_environment.config import default_config

# Import bot selectors
import ae_manager_new
import ae_manager_old
import ae_manager_gemini
import ae_manager_f1
import ae_manager_f2
import ae_manager_f3
import ae_manager_fall
import ae_manager_f12
import ae_manager_f13
import ae_manager_f23

AGENT_MAP = {
    "new": ae_manager_new.AEManager,
    "newer": ae_manager_new.AEManager,
    "old": ae_manager_old.AEManager,
    "gemini": ae_manager_gemini.AEManager,
    "f1": ae_manager_f1.AEManager,
    "f2": ae_manager_f2.AEManager,
    "f3": ae_manager_f3.AEManager,
    "fall": ae_manager_fall.AEManager,
    "f12": ae_manager_f12.AEManager,
    "f13": ae_manager_f13.AEManager,
    "f23": ae_manager_f23.AEManager,
}

def main():
    parser = argparse.ArgumentParser(description="Test one agent in a specific slot vs 5 enemies.")
    parser.add_argument("--our", type=str, choices=AGENT_MAP.keys(), default="new")
    parser.add_argument("--enemies", type=str, choices=AGENT_MAP.keys(), default="newer")
    parser.add_argument("--slot", type=int, default=0, help="Slot index (0-5) for our agent")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()

    config = default_config()
    config.env.novice = False
    env = bomberman_env.basic_env(env_wrappers=[], cfg=config)
    
    if args.slot < 0 or args.slot >= len(env.possible_agents):
        print("Invalid slot")
        return

    our_class = AGENT_MAP[args.our]
    enemy_class = AGENT_MAP[args.enemies]

    our_agent_id = env.possible_agents[args.slot]

    scores = []
    
    print(f"Testing {args.our} in slot {args.slot} vs 5 {args.enemies} (rounds={args.rounds}, seed={args.seed})", file=sys.stderr)

    for i in tqdm(range(args.rounds)):
        env.reset(seed=args.seed + i)
        
        bots = {}
        for aid in env.possible_agents:
            if aid == our_agent_id:
                bots[aid] = our_class(num_teams=6)
            else:
                bots[aid] = enemy_class(num_teams=6)
                
        total_rewards = {a: 0 for a in env.possible_agents}
        for agent in env.agent_iter():
            observation, _reward, termination, truncation, _info = env.last()
            
            for a in env.agents:
                total_rewards[a] += env.rewards[a]
            
            if termination or truncation:
                action = None
            else:
                action = bots[agent].ae(observation)
                
            env.step(action)

        our_score = total_rewards[our_agent_id]
        scores.append(our_score)
        
    avg_score = np.mean(scores)
    
    print(f"RES|our={args.our}|enemies={args.enemies}|slot={args.slot}|rounds={args.rounds}|mean={avg_score:.2f}")

if __name__ == "__main__":
    main()
