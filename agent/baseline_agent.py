class FixedTimeAgent:
    """
    Switches phase every green_duration steps. Ignores state.

    Params:
        green_duration: int default 10

    Methods:
        select_action(state) -> action
        reset()

    Logic:
        counter counts steps in current green phase
        when counter >= green_duration: return CHANGE, reset counter
        else: return MAINTAIN
        orange phase counts as 1 step automatically
    """
    def __init__(self, green_duration=10):
        self.green_duration = green_duration
        self.counter = 0

    def select_action(self, state):
        # We don't technically need the state because this is a fixed timer.
        # But wait, we need to know if we are in orange phase.
        # Actually, the logic specifies:
        # "counter counts steps in current green phase"
        # "when counter >= green_duration: return CHANGE, reset counter"
        # "else: return MAINTAIN"
        # "orange phase counts as 1 step automatically"
        
        # The environment handles the orange phase transition automatically.
        # So if we return CHANGE, we will go into ORANGE for 1 step, then opposite GREEN.
        # Next step we'll be in ORANGE, and any action is ignored by the env, 
        # but we shouldn't advance our green counter during orange.
        # Wait, the simplest way is to decode the state to know if we are in ORANGE.
        # State encoding: np.ravel_multi_index((qN, qS, qE, qW, phase), (5,5,5,5,3))
        # phase = state % 3
        phase = state % 3
        
        if phase == 2: # ORANGE
            return 0 # Action doesn't matter in orange, maintain is fine.
            
        # If in GREEN phase
        self.counter += 1
        if self.counter >= self.green_duration:
            self.counter = 0
            return 1 # CHANGE
        else:
            return 0 # MAINTAIN

    def reset(self):
        self.counter = 0
