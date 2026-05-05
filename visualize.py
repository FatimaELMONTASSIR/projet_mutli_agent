import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from simulation.intersection import Intersection
from agent.q_agent import QLearningAgent

def plot_training_curves(ql_rewards, bl_rewards, scenario):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    episodes = np.arange(1, len(ql_rewards) + 1)
    
    # LEFT: Episode rewards over training
    ax1.plot(episodes, ql_rewards, color='blue', alpha=0.3)
    
    # Smoothing
    window = 50
    if len(ql_rewards) >= window:
        smoothed = np.convolve(ql_rewards, np.ones(window)/window, mode='valid')
        ax1.plot(episodes[window-1:], smoothed, color='blue', label='Q-Learning')
    else:
        ax1.plot(episodes, ql_rewards, color='blue', label='Q-Learning')
        
    bl_mean = np.mean(bl_rewards)
    ax1.axhline(y=bl_mean, color='orange', linestyle='--', label='Baseline')
    
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Training Rewards')
    ax1.legend()
    ax1.grid(True)
    
    # RIGHT: Epsilon decay
    epsilons = [max(0.01, 1.0 * (0.995 ** ep)) for ep in episodes]
    ax2.plot(episodes, epsilons, color='green')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Epsilon')
    ax2.set_title('Exploration Rate (ε) Decay')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'figures/training_curves_{scenario}.png', dpi=150)
    plt.close()

def plot_comparison_bar(ql_stats, bl_stats, scenario):
    labels = ['Mean Reward', 'Mean Queue Length']
    ql_means = [ql_stats['mean_reward'], ql_stats['mean_queue']]
    ql_stds = [ql_stats['std_reward'], ql_stats['std_queue']]
    bl_means = [bl_stats['mean_reward'], bl_stats['mean_queue']]
    bl_stds = [bl_stats['std_reward'], bl_stats['std_queue']]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, ql_means, width, yerr=ql_stds, label='Q-Learning', capsize=5, color='tab:blue')
    rects2 = ax.bar(x + width/2, bl_means, width, yerr=bl_stds, label='Baseline', capsize=5, color='tab:orange')

    ax.set_ylabel('Values')
    ax.set_title(f'Q-Learning vs Baseline — {scenario}')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    ax.bar_label(rects1, fmt='%.1f', padding=3)
    ax.bar_label(rects2, fmt='%.1f', padding=3)

    plt.tight_layout()
    plt.savefig(f'figures/comparison_{scenario}.png', dpi=150)
    plt.close()

def plot_queue_evolution(ql_queues, bl_queues, scenario):
    fig, ax = plt.subplots(figsize=(12, 4))
    
    steps = np.arange(len(ql_queues))
    ax.plot(steps, ql_queues, color='blue', linestyle='-', label='Q-Learning')
    ax.plot(steps, bl_queues, color='orange', linestyle='--', label='Baseline')
    ax.fill_between(steps, ql_queues, color='blue', alpha=0.1)
    
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Total Queue Length')
    ax.set_title('Queue Evolution Over Time')
    ax.legend()
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'figures/queue_evolution_{scenario}.png', dpi=150)
    plt.close()

def plot_q_table_heatmap(q_table, scenario):
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Sample 60 evenly spaced states
    indices = np.linspace(0, q_table.shape[0] - 1, 60, dtype=int)
    sampled_q = q_table[indices]
    
    sns.heatmap(sampled_q, cmap='RdYlGn', ax=ax, xticklabels=['MAINTAIN', 'CHANGE'], yticklabels=indices)
    ax.set_title('Q-Table Heatmap (sample of 60 states)')
    ax.set_xlabel('Action')
    ax.set_ylabel('State Index')
    
    plt.tight_layout()
    plt.savefig(f'figures/q_table_{scenario}.png', dpi=150)
    plt.close()

def plot_alpha_sensitivity(scenario, lambdas):
    alphas = [0.01, 0.05, 0.1, 0.3, 0.5]
    final_rewards = []
    
    for alpha in alphas:
        agent = QLearningAgent(alpha=alpha)
        env = Intersection(lambdas=lambdas)
        
        ep_rewards = []
        for ep in range(500):
            state = env.reset()
            done = False
            tot = 0
            while not done:
                action = agent.select_action(state)
                next_state, reward, done, info = env.step(action)
                agent.update(state, action, reward, next_state, done)
                state = next_state
                tot += reward
            ep_rewards.append(tot)
            agent.decay_epsilon()
            
        final_rewards.append(np.mean(ep_rewards[-100:]))
        
    best_idx = np.argmax(final_rewards)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(alphas, final_rewards, marker='o', linestyle='-')
    ax.plot(alphas[best_idx], final_rewards[best_idx], marker='*', color='red', markersize=15)
    
    ax.set_xlabel('Alpha (α)')
    ax.set_ylabel('Mean Reward (last 100 ep)')
    ax.set_title('Alpha Sensitivity')
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'figures/alpha_sensitivity_{scenario}.png', dpi=150)
    plt.close()

def plot_scenarios_comparison(balanced_ql, balanced_bl, asym_ql, asym_bl):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    window = 50
    # Balanced
    ax1.plot(np.convolve(balanced_ql, np.ones(window)/window, mode='valid'), label='Q-Learning')
    ax1.axhline(y=np.mean(balanced_bl), color='orange', linestyle='--', label='Baseline')
    ax1.set_title('Balanced Scenario')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Smoothed Reward')
    ax1.legend()
    ax1.grid(True)
    
    # Asymmetric
    ax2.plot(np.convolve(asym_ql, np.ones(window)/window, mode='valid'), label='Q-Learning')
    ax2.axhline(y=np.mean(asym_bl), color='orange', linestyle='--', label='Baseline')
    ax2.set_title('Asymmetric Scenario')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Smoothed Reward')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('figures/scenarios_comparison.png', dpi=150)
    plt.close()
