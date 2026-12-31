<div align="center">

<img src="assets/readme-overview.png" alt="Flappy Bird AI - Reinforcement Learning with DQN" width="100%"/>

# 🐦 Flappy Bird AI
### Reinforcement Learning with Deep Q-Network (DQN)

**An AI agent that learns to play Flappy Bird through interaction and rewards.**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Reinforcement Learning](https://img.shields.io/badge/AI-Reinforcement%20Learning-2EA44F)](https://en.wikipedia.org/wiki/Reinforcement_learning)
[![DQN](https://img.shields.io/badge/Algorithm-DQN-7057ff)](https://arxiv.org/abs/1312.5602)

[Repository](https://github.com/aga-somya-796/Flappy_Bird_Agent)

</div>

---

## 🧠 About the Project

Flappy Bird AI is a Reinforcement Learning project in which an agent learns to play the Flappy Bird game autonomously. Instead of following hard-coded movements, the agent interacts with the game environment, receives rewards, and improves its action selection using a Deep Q-Network (DQN).

The goal is to learn when to flap and when to avoid flapping so the bird can pass through pipes and maximize its reward.

## 🎮 Project Visual

<div align="center">
<img src="assets/project-showcase.png" alt="Flappy Bird AI project visual showcase" width="92%"/>
</div>

## ⚙️ How the Agent Learns

1. **Observe:** Receive the current game state.
2. **Choose an action:** Select an action using the agent's policy.
3. **Interact:** Apply the action in the game environment.
4. **Receive feedback:** Get the reward and next state.
5. **Learn:** Use stored experiences to improve future decisions.
6. **Repeat:** Continue interacting and updating the policy.

## 🏗️ DQN & Learning Architecture

<div align="center">
<img src="assets/architecture-showcase.png" alt="DQN reinforcement learning system architecture" width="92%"/>
</div>

### Core Reinforcement Learning Concepts

- **Deep Q-Network (DQN):** Estimates action values from the observed state.
- **Experience Replay:** Reuses past transitions during training.
- **Target Network:** Helps stabilize target-value estimation.
- **Epsilon-Greedy Exploration:** Balances trying actions and using the learned policy.

## 📂 Project Structure

```text
Flappy_Bird_Agent/
│
├── agent.py
├── dqn.py
├── experience_replay.py
├── game_flappy_bird.py
├── parameters.yaml
│
├── runs/                 # Training outputs (keep local if ignored)
├── __pycache__/          # Python cache (do not commit)
├── .gitignore
└── README.md
```

## 🧰 Tech Stack

<div align="center">

| Technology | Usage |
|---|---|
| Python | Main programming language |
| PyTorch | Neural network implementation |
| YAML | Training parameter configuration |
| Reinforcement Learning | Agent learning approach |
| DQN | Value-based deep RL algorithm |

</div>

## 🚀 Getting Started

Clone the repository:

```bash
git clone https://github.com/aga-somya-796/Flappy_Bird_Agent.git
cd Flappy_Bird_Agent
```

Install the dependencies required by the source code in your environment. If you add a `requirements.txt` file to the repository, install them with:

```bash
pip install -r requirements.txt
```

Check the command-line options supported by the project:

```bash
python agent.py --help
```

> Run the training and evaluation commands supported by your current `agent.py` implementation. Keep this section in sync with the actual CLI arguments in the repository.

## 📚 What This Project Demonstrates

- Practical understanding of Reinforcement Learning.
- Applying Deep Q-Learning to a game environment.
- Agent-environment interaction and reward-based learning.
- Experience replay and exploration strategies.
- Building and experimenting with a PyTorch-based AI agent.

## 🔭 Possible Improvements

- Compare DQN with Double DQN or Dueling DQN.
- Plot episode rewards and training progress.
- Experiment with reward shaping and exploration schedules.
- Evaluate the trained agent across multiple runs.

## 👨‍💻 Author

<div align="center">

**Somya Agarwal**

AI/ML Engineering • Deep Learning • Reinforcement Learning

[GitHub Profile](https://github.com/aga-somya-796) · [Project Repository](https://github.com/aga-somya-796/Flappy_Bird_Agent)

</div>

---

<div align="center">

**⭐ If you find this project interesting, consider starring the repository!**

</div>
