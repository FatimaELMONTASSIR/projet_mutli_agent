import numpy as np

class Intersection:
    """
    Params:
        lambdas: dict {'N':float, 'S':float, 'E':float, 'W':float}
        mus:     dict {'N':float, 'S':float, 'E':float, 'W':float} default 1.5
        max_steps: int default 500
        seed: int default None
    """
    def __init__(self, lambdas, mus=None, max_steps=500, seed=None):
        self.lambdas = lambdas
        self.mus = mus if mus is not None else {'N': 1.5, 'S': 1.5, 'E': 1.5, 'W': 1.5}
        self.max_steps = max_steps
        if seed is not None:
            np.random.seed(seed)

        self.shape = (5, 5, 5, 5, 3)  # qN, qS, qE, qW, phase
        self.n_states = np.prod(self.shape)

        self.qN = 0
        self.qS = 0
        self.qE = 0
        self.qW = 0
        self.phase = 0  # 0=NS_GREEN, 1=EO_GREEN, 2=ORANGE
        self.next_phase_after_orange = 1
        self.t = 0

    def reset(self):
        self.qN = 0
        self.qS = 0
        self.qE = 0
        self.qW = 0
        self.phase = 0
        self.next_phase_after_orange = 1
        self.t = 0
        return self.encode_state(self.qN, self.qS, self.qE, self.qW, self.phase)

    def decode_state(self, index):
        return np.unravel_index(index, self.shape)

    def encode_state(self, qN, qS, qE, qW, phase):
        return np.ravel_multi_index((qN, qS, qE, qW, phase), self.shape)

    def step(self, action):
        # Action: 0=MAINTAIN, 1=CHANGE

        # Determine next phase based on action
        if self.phase == 2:  # ORANGE -> auto-transition
            self.phase = self.next_phase_after_orange
        else:  # GREEN phase
            if action == 1:  # CHANGE
                self.next_phase_after_orange = 1 if self.phase == 0 else 0
                self.phase = 2  # Go to ORANGE
            # else MAINTAIN -> phase stays the same

        # Arrivals ~ Poisson
        aN = np.random.poisson(self.lambdas['N'])
        aS = np.random.poisson(self.lambdas['S'])
        aE = np.random.poisson(self.lambdas['E'])
        aW = np.random.poisson(self.lambdas['W'])

        # Departures
        dN = self.mus['N'] if self.phase == 0 else 0
        dS = self.mus['S'] if self.phase == 0 else 0
        dE = self.mus['E'] if self.phase == 1 else 0
        dW = self.mus['W'] if self.phase == 1 else 0

        # Update queues
        self.qN = int(np.clip(self.qN + aN - dN, 0, 4))
        self.qS = int(np.clip(self.qS + aS - dS, 0, 4))
        self.qE = int(np.clip(self.qE + aE - dE, 0, 4))
        self.qW = int(np.clip(self.qW + aW - dW, 0, 4))

        self.t += 1
        done = (self.t >= self.max_steps)

        # Récompense pondérée par lambda
        # Chaque branche pénalisée proportionnellement à son taux d'arrivée
        # Évite que l'agent ignore les branches peu chargées
        total_lambda = sum(self.lambdas.values())
        reward = -(
            self.qN * (1 + self.lambdas['N'] / total_lambda) +
            self.qS * (1 + self.lambdas['S'] / total_lambda) +
            self.qE * (1 + self.lambdas['E'] / total_lambda) +
            self.qW * (1 + self.lambdas['W'] / total_lambda)
        )

        next_state_index = self.encode_state(self.qN, self.qS, self.qE, self.qW, self.phase)

        info = {
            'queues': [self.qN, self.qS, self.qE, self.qW],
            'phase': self.phase,
            'step': self.t
        }
        return next_state_index, reward, done, info