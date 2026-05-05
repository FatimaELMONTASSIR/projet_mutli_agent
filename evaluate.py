import argparse
import os
import numpy as np
from simulation.intersection import Intersection
from agent.q_agent import QLearningAgent
from agent.baseline_agent import FixedTimeAgent
import visualize

def run_eval_episode(env, agent):
    state = env.reset()
    if hasattr(agent, 'reset'):
        agent.reset()
        
    total_reward = 0
    queues = []
    done = False
    
    while not done:
        action = agent.select_action(state)
        state, reward, done, info = env.step(action)
        queues.append(info['queues'])
        total_reward += reward
        
    return total_reward, queues

def evaluate(episodes, scenario, lambdas):
    q_agent = QLearningAgent(epsilon=0.0) # pure exploitation
    q_table_path = f'agent/q_table_{scenario}.npy'
    if not os.path.exists(q_table_path):
        print(f"Error: {q_table_path} not found. Run train.py first.")
        return
        
    q_agent.load(q_table_path)
    bl_agent = FixedTimeAgent(green_duration=10)
    
    ql_rewards, bl_rewards = [], []
    ql_total_queues, bl_total_queues = [], []
    ql_all_queues, bl_all_queues = [], []
    
    for ep in range(episodes):
        state_seed = np.random.get_state()
        
        # Eval QL
        np.random.set_state(state_seed)
        env = Intersection(lambdas=lambdas)
        reward, queues = run_eval_episode(env, q_agent)
        ql_rewards.append(reward)
        ql_total_queues.append([sum(q) for q in queues])
        ql_all_queues.append(queues) # list of lists
        
        # Eval Baseline
        np.random.set_state(state_seed)
        env = Intersection(lambdas=lambdas)
        reward, queues = run_eval_episode(env, bl_agent)
        bl_rewards.append(reward)
        bl_total_queues.append([sum(q) for q in queues])
        bl_all_queues.append(queues)

    # Compute metrics
    ql_stats = {
        'mean_reward': np.mean(ql_rewards),
        'std_reward': np.std(ql_rewards),
        'mean_queue': np.mean(ql_total_queues),
        'std_queue': np.std([np.mean(q) for q in ql_total_queues]),
        'mean_queue_n': np.mean([[q[0] for q in ep_queues] for ep_queues in ql_all_queues]),
        'mean_queue_s': np.mean([[q[1] for q in ep_queues] for ep_queues in ql_all_queues]),
        'mean_queue_e': np.mean([[q[2] for q in ep_queues] for ep_queues in ql_all_queues]),
        'mean_queue_w': np.mean([[q[3] for q in ep_queues] for ep_queues in ql_all_queues]),
    }
    
    bl_stats = {
        'mean_reward': np.mean(bl_rewards),
        'std_reward': np.std(bl_rewards),
        'mean_queue': np.mean(bl_total_queues),
        'std_queue': np.std([np.mean(q) for q in bl_total_queues]),
        'mean_queue_n': np.mean([[q[0] for q in ep_queues] for ep_queues in bl_all_queues]),
        'mean_queue_s': np.mean([[q[1] for q in ep_queues] for ep_queues in bl_all_queues]),
        'mean_queue_e': np.mean([[q[2] for q in ep_queues] for ep_queues in bl_all_queues]),
        'mean_queue_w': np.mean([[q[3] for q in ep_queues] for ep_queues in bl_all_queues]),
    }

    # Print table
    print(f"\nEvaluation Results — {scenario.capitalize()} Scenario ({episodes} episodes)")
    print("-" * 55)
    print(f"{'Metric':<20} | {'Q-Learning':<15} | {'Baseline':<15}")
    print("-" * 55)
    print(f"{'Mean Reward':<20} | {ql_stats['mean_reward']:>7.2f} ± {ql_stats['std_reward']:<4.2f} | {bl_stats['mean_reward']:>7.2f} ± {bl_stats['std_reward']:<4.2f}")
    print(f"{'Mean Queue Total':<20} | {ql_stats['mean_queue']:>15.2f} | {bl_stats['mean_queue']:>15.2f}")
    print(f"{'Mean Queue N':<20} | {ql_stats['mean_queue_n']:>15.2f} | {bl_stats['mean_queue_n']:>15.2f}")
    print(f"{'Mean Queue S':<20} | {ql_stats['mean_queue_s']:>15.2f} | {bl_stats['mean_queue_s']:>15.2f}")
    print(f"{'Mean Queue E':<20} | {ql_stats['mean_queue_e']:>15.2f} | {bl_stats['mean_queue_e']:>15.2f}")
    print(f"{'Mean Queue W':<20} | {ql_stats['mean_queue_w']:>15.2f} | {bl_stats['mean_queue_w']:>15.2f}")
    print("-" * 55)

    # Plot comparison bar and queue evolution
    os.makedirs('figures', exist_ok=True)
    visualize.plot_comparison_bar(ql_stats, bl_stats, scenario)
    
    # We plot the evolution of the first eval episode as representative
    visualize.plot_queue_evolution(ql_total_queues[0], bl_total_queues[0], scenario)
    
    return ql_stats, bl_stats, ql_rewards, bl_rewards

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=str, choices=['balanced', 'asymmetric'], default='balanced')
    parser.add_argument('--episodes', type=int, default=200)
    args = parser.parse_args()

    np.random.seed(42)

    if args.scenario == 'balanced':
        lambdas = {'N': 0.5, 'S': 0.5, 'E': 0.5, 'W': 0.5}
    else:
        lambdas = {'N': 1.2, 'S': 1.2, 'E': 0.3, 'W': 0.3}

    evaluate(args.episodes, args.scenario, lambdas)

if __name__ == '__main__':
    main()
