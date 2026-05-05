# Traffic RL — Intelligent Traffic Light Control

## Installation
pip install -r requirements.txt

## Usage

### Step 1 — Train
python train.py --scenario balanced
python train.py --scenario asymmetric

### Step 2 — Evaluate
python evaluate.py --scenario balanced
python evaluate.py --scenario asymmetric

### Step 3 — Live Demo 🚦
python demo.py --scenario balanced
python demo.py --scenario asymmetric

# Demo Controls:
# Speed slider  → adjust animation speed
# PAUSE/RESUME  → freeze/unfreeze the simulation
# RESET         → restart both agents from step 0

## MDP Summary
| Component | Definition              |
|-----------|------------------------|
| S         | (qN,qS,qE,qW,φ) 1875 states |
| A         | MAINTAIN, CHANGE        |
| R         | −Σqi ∈ [−16, 0]         |
| γ         | 0.99                    |
| T         | Stochastic → Q-Learning |

## Figures generated
- figures/training_curves_{scenario}.png
- figures/comparison_{scenario}.png
- figures/queue_evolution_{scenario}.png
- figures/q_table_{scenario}.png
- figures/alpha_sensitivity_{scenario}.png
- figures/scenarios_comparison.png
