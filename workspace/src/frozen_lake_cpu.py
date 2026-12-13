from collections import namedtuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard.writer import SummaryWriter

GAMMA = 0.9
HIDDEN_SIZE = 128
BATCH_SIZE = 100
PERCENTILE = 30
SOLVED_REWARD = 0.7  # slippery FrozenLake can't be solved much above ~0.74


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Net(nn.Module):
    def __init__(self, obs_size, hidden_size, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DiscreteOneHotWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        assert isinstance(env.observation_space, gym.spaces.Discrete)
        shape = (env.observation_space.n,)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape, np.float32)

    def observation(self, observation):
        res = np.zeros(self.observation_space.shape, dtype=np.float32)
        res[observation] = 1.0
        return res


Episode = namedtuple("Episode", ["reward", "steps"])
EpisodeStep = namedtuple("EpisodeStep", ["observation", "action"])


def iterate_batches(env, net, batch_size, device):
    batch = []
    episode_reward = 0.0
    episode_steps = []
    obs, _ = env.reset()
    sm = nn.Softmax(dim=1)

    while True:
        obs_v = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            act_probs = sm(net(obs_v)).cpu().numpy()[0]
        action = np.random.choice(len(act_probs), p=act_probs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        episode_reward += reward
        episode_steps.append(EpisodeStep(obs, action))

        if terminated or truncated:
            batch.append(Episode(episode_reward, episode_steps))
            episode_reward = 0.0
            episode_steps = []
            next_obs, _ = env.reset()
            if len(batch) == batch_size:
                yield batch
                batch = []

        obs = next_obs


def filter_batch(batch, percentile):
    disc_rewards = [s.reward * (GAMMA ** len(s.steps)) for s in batch]
    reward_bound = np.percentile(disc_rewards, percentile)

    train_obs, train_act = [], []
    elite_batch = []
    for example, discounted_reward in zip(batch, disc_rewards):
        if discounted_reward > reward_bound:
            train_obs.extend(step.observation for step in example.steps)
            train_act.extend(step.action for step in example.steps)
            elite_batch.append(example)

    return elite_batch, train_obs, train_act, reward_bound


if __name__ == "__main__":
    device = torch.device("cpu")
    print(f"Using device: {device}")

    env = DiscreteOneHotWrapper(gym.make("FrozenLake-v1"))
    obs_size = env.observation_space.shape[0]
    n_actions = env.action_space.n

    net = Net(obs_size, HIDDEN_SIZE, n_actions).to(device)
    objective = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    writer = SummaryWriter(comment="-frozen-lake")

    full_batch = []
    for iter_no, batch in enumerate(iterate_batches(env, net, BATCH_SIZE, device)):
        reward_mean = float(np.mean([s.reward for s in batch]))
        full_batch, obs, acts, reward_bound = filter_batch(full_batch + batch, PERCENTILE)
        if not full_batch:
            continue
        obs_v = torch.as_tensor(np.array(obs), dtype=torch.float32, device=device)
        act_v = torch.as_tensor(acts, dtype=torch.long, device=device)
        full_batch = full_batch[-500:]

        optimizer.zero_grad()
        loss_v = objective(net(obs_v), act_v)
        loss_v.backward()
        optimizer.step()

        print(f"{iter_no}: loss={loss_v.item():.3f}, reward_mean={reward_mean:.3f}, rw_bound={reward_bound:.3f}")
        writer.add_scalar("loss", loss_v.item(), iter_no)
        writer.add_scalar("reward_bound", reward_bound, iter_no)
        writer.add_scalar("reward_mean", reward_mean, iter_no)
        if reward_mean > SOLVED_REWARD:
            print("Solved!")
            break

    writer.close()