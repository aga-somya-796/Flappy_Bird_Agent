import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse
import random
import re

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)


class Agent:

    def __init__(self, param_set):

        self.param_set = param_set

        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]

        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]

        self.loss_fn = nn.SmoothL1Loss()

        self.LOG_FILE = os.path.join(
            RUNS_DIR,
            f"{self.param_set}.log"
        )

        self.MODEL_FILE = os.path.join(
            RUNS_DIR,
            f"{self.param_set}.pt"
        )

        self.CHECKPOINT_FILE = os.path.join(
            RUNS_DIR,
            f"{self.param_set}_checkpoint.pt"
        )

    def get_last_episode_from_log(self):

        if not os.path.exists(self.LOG_FILE):
            return 0

        last_episode = 0

        with open(self.LOG_FILE, "r") as f:
            for line in f:
                match = re.search(
                    r"episode=(\d+)",
                    line
                )

                if match:
                    episode = int(match.group(1))
                    last_episode = max(
                        last_episode,
                        episode
                    )

                match = re.search(
                    r"episode=(\d+)",
                    line
                )

                if match:
                    episode = int(match.group(1))
                    last_episode = max(
                        last_episode,
                        episode
                    )

        return last_episode

    def run(self, is_training=True, render=False):

        env = gym.make(
            "FlappyBird-v0",
            render_mode="human" if render else None
        )

        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n

        policy_dqn = DQN(
            num_states,
            num_actions
        ).to(device)

        if is_training:

            memory = ReplayMemory(
                self.replay_memory_size
            )

            target_dqn = DQN(
                num_states,
                num_actions
            ).to(device)

            self.optimizer = optim.Adam(
                policy_dqn.parameters(),
                lr=self.alpha
            )

            start_episode = 0
            epsilon = self.epsilon_init
            best_reward = float("-inf")
            steps = 0

            if os.path.exists(self.CHECKPOINT_FILE):

                print("Loading training checkpoint...")

                checkpoint = torch.load(
                    self.CHECKPOINT_FILE,
                    map_location=device,
                    weights_only=False
                )

                policy_dqn.load_state_dict(
                    checkpoint["policy_dqn"]
                )

                target_dqn.load_state_dict(
                    checkpoint["target_dqn"]
                )

                self.optimizer.load_state_dict(
                    checkpoint["optimizer"]
                )

                start_episode = checkpoint["episode"]
                epsilon = checkpoint["epsilon"]
                best_reward = checkpoint["best_reward"]
                steps = checkpoint["steps"]

                print(
                    f"Resuming from episode "
                    f"{start_episode}"
                )

                print(
                    f"Best reward: {best_reward}"
                )

                print(
                    f"Epsilon: {epsilon}"
                )

            elif os.path.exists(self.MODEL_FILE):

                print(
                    "Existing best model found."
                )

                print(
                    "Loading previous learned weights..."
                )

                policy_dqn.load_state_dict(
                    torch.load(
                        self.MODEL_FILE,
                        map_location=device,
                        weights_only=True
                    )
                )

                target_dqn.load_state_dict(
                    policy_dqn.state_dict()
                )

                start_episode = (
                    self.get_last_episode_from_log()
                )

                epsilon = self.epsilon_min

                print(
                    f"Previous training detected "
                    f"up to approximately episode "
                    f"{start_episode}"
                )

                print(
                    f"Starting from episode "
                    f"{start_episode + 1}"
                )

                print(
                    f"Starting epsilon: {epsilon}"
                )

                print(
                    "Previous best model weights "
                    "have been preserved."
                )

                with open(self.LOG_FILE, "r") as f:
                    for line in f:

                        match = re.search(
                            r"best reward = "
                            r"([-+]?\d*\.?\d+)",
                            line
                        )

                        if match:
                            reward = float(
                                match.group(1)
                            )

                            best_reward = max(
                                best_reward,
                                reward
                            )

            else:

                print(
                    "No previous model found."
                )

                print(
                    "Starting training from scratch."
                )

                target_dqn.load_state_dict(
                    policy_dqn.state_dict()
                )

        else:

            if not os.path.exists(
                self.MODEL_FILE
            ):

                print(
                    "Model file not found."
                )

                env.close()
                return

            policy_dqn.load_state_dict(
                torch.load(
                    self.MODEL_FILE,
                    map_location=device,
                    weights_only=True
                )
            )

            policy_dqn.eval()

            print(
                "Loaded best model for testing."
            )

        try:

            for episode in range(
                start_episode + 1 if is_training else 1,
                1000000
            ):

                state, _ = env.reset()

                state = torch.tensor(
                    state,
                    dtype=torch.float32,
                    device=device
                )

                episode_reward = 0
                terminated = False

                while not terminated:

                    if (
                        is_training
                        and random.random() < epsilon
                    ):

                        action = env.action_space.sample()

                        action = torch.tensor(
                            action,
                            dtype=torch.long,
                            device=device
                        )

                    else:

                        with torch.no_grad():

                            action = policy_dqn(
                                state.unsqueeze(0)
                            ).squeeze(0).argmax()

                    next_state, reward, terminated, _, _ = env.step(
                        action.item()
                    )

                    episode_reward += reward

                    reward_tensor = torch.tensor(
                        reward,
                        dtype=torch.float32,
                        device=device
                    )

                    next_state_tensor = torch.tensor(
                        next_state,
                        dtype=torch.float32,
                        device=device
                    )

                    if is_training:

                        memory.append(
                            (
                                state,
                                action,
                                next_state_tensor,
                                reward_tensor,
                                terminated
                            )
                        )

                        steps += 1

                        if len(memory) >= self.mini_batch_size:

                            mini_batch = memory.sample(
                                self.mini_batch_size
                            )

                            self.optimize(
                                mini_batch,
                                policy_dqn,
                                target_dqn
                            )

                        if steps >= self.network_sync_rate:

                            target_dqn.load_state_dict(
                                policy_dqn.state_dict()
                            )

                            steps = 0

                    state = next_state_tensor

                if is_training:

                    print(
                        f"episode={episode} "
                        f"reward={episode_reward:.2f} "
                        f"epsilon={epsilon:.4f}"
                    )

                    epsilon = max(
                        epsilon * self.epsilon_decay,
                        self.epsilon_min
                    )

                    if episode_reward > best_reward:

                        best_reward = episode_reward

                        print(
                            f"NEW BEST REWARD: "
                            f"{best_reward:.2f}"
                        )

                        torch.save(
                            policy_dqn.state_dict(),
                            self.MODEL_FILE
                        )

                        with open(
                            self.LOG_FILE,
                            "a"
                        ) as f:

                            f.write(
                                f"best reward = "
                                f"{best_reward} "
                                f"for episode={episode}\n"
                            )

                    if episode % 100 == 0:

                        self.save_checkpoint(
                            policy_dqn,
                            target_dqn,
                            episode,
                            epsilon,
                            best_reward,
                            steps
                        )

                else:

                    print(
                        f"episode={episode} "
                        f"reward={episode_reward:.2f}"
                    )

        except KeyboardInterrupt:

            print("\nTraining interrupted.")

            if is_training:

                self.save_checkpoint(
                    policy_dqn,
                    target_dqn,
                    episode,
                    epsilon,
                    best_reward,
                    steps
                )

                print(
                    "Training checkpoint saved."
                )

        finally:

            env.close()

    def save_checkpoint(
        self,
        policy_dqn,
        target_dqn,
        episode,
        epsilon,
        best_reward,
        steps
    ):

        checkpoint = {
            "episode": episode,
            "epsilon": epsilon,
            "best_reward": best_reward,
            "steps": steps,
            "policy_dqn": policy_dqn.state_dict(),
            "target_dqn": target_dqn.state_dict(),
            "optimizer": self.optimizer.state_dict()
        }

        torch.save(
            checkpoint,
            self.CHECKPOINT_FILE
        )

    def optimize(
        self,
        mini_batch,
        policy_dqn,
        target_dqn
    ):

        states, actions, next_states, rewards, terminations = zip(
            *mini_batch
        )

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)

        terminations = torch.tensor(
            terminations,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():

            next_q_values = target_dqn(
                next_states
            ).max(dim=1)[0]

            target_q = rewards + (
                1 - terminations
            ) * self.gamma * next_q_values

        current_q = policy_dqn(
            states
        ).gather(
            dim=1,
            index=actions.unsqueeze(1)
        ).squeeze(1)

        loss = self.loss_fn(
            current_q,
            target_q
        )

        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            policy_dqn.parameters(),
            max_norm=10.0
        )

        self.optimizer.step()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train or test DQN model."
    )

    parser.add_argument(
        "hyperparameters",
        help="Parameter set from parameters.yaml"
    )

    parser.add_argument(
        "--train",
        help="Training mode",
        action="store_true"
    )

    args = parser.parse_args()

    dql = Agent(
        param_set=args.hyperparameters
    )

    if args.train:

        dql.run(
            is_training=True
        )

    else:

        dql.run(
            is_training=False,
            render=True
        )