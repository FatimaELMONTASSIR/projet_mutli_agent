import numpy as np

class QLearningAgent:
    """
    Tabular Q-Learning from scratch. No RL library.

    Params:
        n_states: 1875
        n_actions: 2
        alpha: 0.1
        gamma: 0.99
        epsilon: 1.0
        epsilon_min: 0.01
        epsilon_decay: 0.998

    Q-table: np.zeros((1875, 2))

    Methods:
        select_action(state) -> action   # epsilon-greedy
        update(state, action, reward, next_state, done)
            Q(s,a) <- Q(s,a) + alpha*[r + gamma*max Q(s',a') - Q(s,a)]
            if done: target = r
        decay_epsilon()
        get_policy() -> np.array shape (1875,)
        save(path)   # np.save
        load(path)   # np.load
    """
    def __init__(self, n_states=1875, n_actions=2, alpha=0.1, gamma=0.99, 
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = np.zeros((n_states, n_actions))

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.q_table[state])

    def update(self, state, action, reward, next_state, done):
        best_next_action = np.argmax(self.q_table[next_state])
        td_target = reward + (0 if done else self.gamma * self.q_table[next_state][best_next_action])
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.alpha * td_error

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            self.epsilon = max(self.epsilon_min, self.epsilon)

    def get_policy(self):
        return np.argmax(self.q_table, axis=1)

    def save(self, path):
        np.save(path, self.q_table)

    def load(self, path):
        self.q_table = np.load(path)
