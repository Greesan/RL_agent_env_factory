# GridWorld RL Visualization

An interactive Jupyter notebook for visualizing reinforcement learning algorithms (Q-Learning, SARSA, Expected SARSA) on a GridWorld environment with multiple exploration strategies.

## Features

- **Multiple RL Algorithms**: Q-Learning, SARSA, Expected SARSA
- **Exploration Strategies**: ε-greedy, ε-decay, Softmax, UCB
- **Visual Evolution Tracking**: Snapshot-based visualization showing policy evolution over episodes
- **Heatmap Visualization**: Q-values and state visit frequencies with colorbar
- **Runtime Parameter Tracking**: Real-time epsilon values for decay strategies
- **Policy Arrows**: Visual policy representation with visit-based transparency

## Architecture

```
┌─────────────────┐
│   gridWorld     │  Environment class
│                 │  - Grid layout & rewards
│  - reset()      │  - State transitions
│  - step()       │  - Goal detection
└────────┬────────┘
         │
         │ provides state/reward
         ▼
┌─────────────────┐      snapshots      ┌──────────────────┐
│ GridWorldAgent  │ ─────────────────▶  │    EvoViewer     │
│                 │                      │                  │
│ - Q-Learning    │  episode tracking    │ - Visualization  │
│ - SARSA         │ ◀─────────────────   │ - Heatmaps       │
│ - Exp. SARSA    │                      │ - Policy display │
│                 │                      │ - Runtime params │
│ - train()       │                      │ - Colorbar       │
│ - get_params()  │                      └──────────────────┘
└─────────────────┘

Data Flow:
1. Agent interacts with environment during training
2. EvoViewer captures snapshots at specified episodes
3. Visualizations display Q-values, policies, and runtime parameters
```

### Class Responsibilities

**gridWorld** (Environment)
- Manages 4x4 grid with goal state and cliff penalty
- Handles state transitions and reward logic
- Provides reset() and step() interface

**GridWorldAgent** (RL Training)
- Implements Q-Learning, SARSA, Expected SARSA algorithms
- Supports ε-greedy, ε-decay, softmax, UCB exploration
- Tracks Q-table and state visits
- Intelligent parameter extraction via get_params()

**EvoViewer** (Visualization)
- Snapshot-based tracking at specified episodes
- Generates heatmaps with Q-values and visit frequencies
- Displays policy arrows with transparency based on visits
- Tracks runtime parameters (e.g., current epsilon during decay)
- Fail-fast synchronization validation

## Dependencies

```bash
pip install numpy matplotlib jupyter
```

**Required packages**:
- `numpy` - Array operations and Q-table management
- `matplotlib` - Visualization and heatmap generation
- `jupyter` - Notebook environment

**Python version**: Python 3.7+

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Greesan/RL_agent_env_factory.git
cd RL_agent_env_factory
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Launch Jupyter:
```bash
jupyter notebook gridworld.ipynb
```

## Usage

### Basic Training Example

```python
# Create environment
env = gridWorld()

# Create viewer for visualization
viewer = EvoViewer(
    env=env,
    total_episodes=5000,
    snapshot_keys=['q_table', 'state_visits']
)

# Create agent with Q-Learning and epsilon-decay
agent = GridWorldAgent(
    env,
    algorithm='q_learning',
    exploration='epsilon_decay',
    alpha=0.1,           # Learning rate
    gamma=0.95,          # Discount factor
    epsilon_start=0.5,   # Initial exploration
    epsilon_end=0.01     # Final exploration
)

# Train the agent
q_table, state_visits = agent.train(episodes=5000, viewer=viewer)

# Visualize policy evolution
viewer.visualize_policy_evolution(params=agent.get_params())
```

### Algorithm Options

**Algorithms** (`algorithm` parameter):
- `'q_learning'` - Off-policy TD control (learns optimal policy)
- `'sarsa'` - On-policy TD control (learns policy being followed)
- `'expected_sarsa'` - On-policy using expected value over actions

**Exploration Strategies** (`exploration` parameter):
- `'epsilon_greedy'` - Fixed ε probability of random action
  - Requires: `epsilon` (e.g., 0.1)
- `'epsilon_decay'` - Exponentially decaying ε over episodes
  - Requires: `epsilon_start`, `epsilon_end` (e.g., 0.5 → 0.01)
- `'softmax'` - Boltzmann exploration based on Q-values
  - Requires: `temperature` (e.g., 1.0)
- `'ucb'` - Upper Confidence Bound exploration
  - Requires: `c` (exploration parameter, e.g., 2.0)

### Customizing Snapshots

```python
# Take snapshots at specific episodes
viewer = EvoViewer(
    env=env,
    total_episodes=5000,
    snapshot_keys=['q_table', 'state_visits'],
    episode_track=[1, 10, 50, 100, 500, 1000, 5000]  # Custom episodes
)
```

Default snapshots: [1, 10, 50, 100, 500, 1000, 5000]

## Technical Details

### Q-Learning vs SARSA vs Expected SARSA

**Q-Learning** (Off-policy):
```
Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]
```
- Learns optimal policy regardless of exploration
- Updates use max Q-value (greedy)

**SARSA** (On-policy):
```
Q(s,a) ← Q(s,a) + α[r + γ·Q(s',a') - Q(s,a)]
```
- Learns policy being followed
- Updates use actual next action a'

**Expected SARSA** (On-policy):
```
Q(s,a) ← Q(s,a) + α[r + γ·E[Q(s',a')] - Q(s,a)]
```
- Uses expected value over all actions
- More stable than SARSA

### Runtime Parameter Tracking

For exploration strategies with changing parameters (e.g., ε-decay), the visualization displays **current** values at each snapshot:

```
Algorithm: q_learning | Exploration: epsilon_decay
ε: 0.5→0.01 (current: 0.398) | α: 0.1 | γ: 0.95 | Episode: 100
```

This shows:
- Initial epsilon: 0.5
- Final epsilon: 0.01
- **Current epsilon at episode 100**: 0.398

### Epsilon Decay Formula

```python
epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-decay_rate * episode)
```

Where `decay_rate` is automatically calculated to reach `epsilon_end` by the final episode.

### Visualization Components

**Heatmap**:
- Color intensity = Q-value magnitude (via colorbar)
- Warmer colors = higher expected return

**Policy Arrows**:
- Direction = optimal action (argmax Q-value)
- Transparency = visit frequency (darker = more visits)

**Parameter Header**:
- Algorithm and exploration strategy
- Relevant hyperparameters (α, γ, ε, etc.)
- Current episode number

## GridWorld Environment

![Project Slideshow](https://github.com/Greesan/RL_agent_env_factory/images/out.gif)
```
┌─────┬─────┬─────┬─────┐
│  0  │  1  │  2  │  3  │
├─────┼─────┼─────┼─────┤
│  4  │  5  │  6  │  7  │
├─────┼─────┼─────┼─────┤
│  8  │  9  │ 10  │ 11  │
├─────┼─────┼─────┼─────┤
│ 12  │ 13  │ 14  │ 15★ │
└─────┴─────┴─────┴─────┘
```

- **Grid**: 4×4 states
- **Actions**: Up, Down, Left, Right (0-3)
- **Goal**: State 15 (bottom-right) → +10 reward
- **Cliff**: State 14 → -100 reward
- **Step cost**: -1 per action
- **Start state**: 0 (top-left)

## Examples

### Comparing Algorithms

```python
algorithms = ['q_learning', 'sarsa', 'expected_sarsa']
exploration = 'epsilon_decay'

for alg in algorithms:
    viewer = EvoViewer(env=env, total_episodes=5000,
                      snapshot_keys=['q_table', 'state_visits'])
    agent = GridWorldAgent(env, algorithm=alg, exploration=exploration,
                          alpha=0.1, gamma=0.95,
                          epsilon_start=0.5, epsilon_end=0.01)
    agent.train(episodes=5000, viewer=viewer)
    viewer.visualize_policy_evolution(params=agent.get_params())
```

### Testing Exploration Strategies

```python
strategies = [
    ('epsilon_greedy', {'epsilon': 0.1}),
    ('epsilon_decay', {'epsilon_start': 0.5, 'epsilon_end': 0.01}),
    ('softmax', {'temperature': 1.0}),
    ('ucb', {'c': 2.0})
]

for explore_name, explore_params in strategies:
    agent = GridWorldAgent(env, algorithm='q_learning',
                          exploration=explore_name,
                          alpha=0.1, gamma=0.95, **explore_params)
    # ... train and visualize
```

## Design Principles

**Fail-Fast Validation**: EvoViewer uses assertions to catch synchronization bugs immediately rather than silently failing.

**Snapshot Fidelity**: Runtime parameters are captured during training, not recalculated, ensuring accurate historical values.

**Separation of Concerns**: Environment (gridWorld), training (GridWorldAgent), and visualization (EvoViewer) are cleanly separated.

**Intelligent Parameter Management**: `get_params()` returns only relevant parameters based on algorithm/exploration combination.

## License

This project is part of the Reinforcement Learning Specialization (University of Alberta) coursework.

## Acknowledgments

Developed as part of the "Sample-based Learning Methods" course focusing on TD learning and Q-learning algorithms.
