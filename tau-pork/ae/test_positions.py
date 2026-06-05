import os
from til_environment import bomberman_env
from til_environment.config import default_config
from tqdm import tqdm, trange
from ae_manager_fall import AEManager as AEManagerFall

def main():
    config = default_config()
    config.env.num_teams = 6
    env = bomberman_env.basic_env(env_wrappers=[], cfg=config)
    
    rounds = 100
    slot_totals = {i: 0.0 for i in range(6)}
    
    print(f"Testing positional bias over {rounds} rounds with identical agents (fall) in all 6 slots...")
    
    for i in trange(rounds):
        ep_seed = i  # Same deterministic seed series as before
        env.reset(seed=ep_seed)
        
        # Instantiate 6 identical fall bots
        bots = {agent: AEManagerFall(num_teams=6) for agent in env.possible_agents}
        
        for agent in tqdm(env.agent_iter(), total=1200, leave=False):
            observation, _reward, termination, truncation, _info = env.last()
            
            # Accumulate rewards for all active agents at this step
            for a in env.agents:
                idx = env.possible_agents.index(a)
                slot_totals[idx] += env.rewards[a]
                
            if termination or truncation:
                action = None
            else:
                action = bots[agent].ae(observation)
                
            env.step(action)
            
    env.close()
    
    print(f"\n=== Average Scores per Position over {rounds} rounds ===")
    for idx in range(6):
        mean_score = slot_totals[idx] / rounds
        print(f"Slot {idx}: {mean_score:>6.1f} points")

if __name__ == "__main__":
    main()
