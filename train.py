import argparse
import os
import numpy as np
from simulation.intersection import Intersection
from agent.q_agent import QLearningAgent
from agent.baseline_agent import FixedTimeAgent
import visualize


def run_episode(env, agent, is_learning=False):
    state = env.reset()
    if hasattr(agent, 'reset'):
        agent.reset()

    total_reward = 0
    done = False

    while not done:
        action = agent.select_action(state)
        next_state, reward, done, info = env.step(action)

        if is_learning:
            agent.update(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward

    return total_reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=6000)
    parser.add_argument('--scenario', type=str, choices=['balanced', 'asymmetric'], default='balanced')
    args = parser.parse_args()

    np.random.seed(42)

    os.makedirs('agent', exist_ok=True)
    os.makedirs('figures', exist_ok=True)

    if args.scenario == 'balanced':
        lambdas = {'N': 0.5, 'S': 0.5, 'E': 0.5, 'W': 0.5}
        epsilon_decay = 0.995
    else:
        lambdas = {'N': 1.2, 'S': 1.2, 'E': 0.3, 'W': 0.3}
        epsilon_decay = 0.997  # Explorer plus longtemps sur asymétrique

    q_agent = QLearningAgent(epsilon=1.0, epsilon_min=0.01, epsilon_decay=epsilon_decay)
    bl_agent = FixedTimeAgent(green_duration=10)

    ql_rewards = []
    bl_rewards = []
    ql_last_100 = []
    bl_last_100 = []

    print(f"Starting training for {args.episodes} episodes on '{args.scenario}' scenario...")

    for ep in range(1, args.episodes + 1):
        # Sauvegarder l'état aléatoire pour comparer équitablement QL et baseline
        state_seed = np.random.get_state()

        env_ql = Intersection(lambdas=lambdas)
        np.random.set_state(state_seed)
        ql_reward = run_episode(env_ql, q_agent, is_learning=True)
        q_agent.decay_epsilon()

        np.random.set_state(state_seed)
        env_bl = Intersection(lambdas=lambdas)
        bl_reward = run_episode(env_bl, bl_agent, is_learning=False)

        ql_rewards.append(ql_reward)
        bl_rewards.append(bl_reward)

        ql_last_100.append(ql_reward)
        bl_last_100.append(bl_reward)
        if len(ql_last_100) > 100:
            ql_last_100.pop(0)
            bl_last_100.pop(0)

        if ep % 100 == 0:
            print(f"Episode {ep:4d} | QL Mean(100): {np.mean(ql_last_100):7.1f} | "
                  f"BL Mean(100): {np.mean(bl_last_100):7.1f} | Epsilon: {q_agent.epsilon:.3f}")

    # Sauvegarder
    q_agent.save(f'agent/q_table_{args.scenario}.npy')
    np.save(f'figures/ql_rewards_{args.scenario}.npy', np.array(ql_rewards))
    np.save(f'figures/bl_rewards_{args.scenario}.npy', np.array(bl_rewards))

    # Visualisations
    visualize.plot_training_curves(ql_rewards, bl_rewards, args.scenario)
    visualize.plot_q_table_heatmap(q_agent.q_table, args.scenario)
    visualize.plot_alpha_sensitivity(args.scenario, lambdas)

    print(f"\nEntraînement terminé. Q-table sauvegardée dans 'agent/q_table_{args.scenario}.npy'")


if __name__ == '__main__':
    main()