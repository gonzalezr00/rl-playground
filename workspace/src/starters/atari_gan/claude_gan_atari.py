import logging
import random
from typing import Any

import ale_py  # uv pip install "gymnasium[atari]"
import cv2
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
from torch.utils.tensorboard.writer import SummaryWriter

gym.register_envs(ale_py)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

BATCH_SIZE = 16
IMAGE_SIZE = 64
DISCR_FILTERS = 64
GENER_FILTERS = 64
LEARNING_RATE = 0.001
LATENT_VECTOR_SIZE = 100
REPORT_EVERY_ITER = 100
SAVE_IMAGE_EVERY_ITER = 100

ENV_NAMES = ("ALE/Breakout-v5", "ALE/AirRaid-v5", "ALE/Pong-v5")


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class InputWrapper(gym.ObservationWrapper):
    """
    Preprocessing of input numpy array:
    1. resize image into predefined size
    2. move color channel axis to a first place
    """

    def __init__(self, env):
        super().__init__(env)
        assert isinstance(self.observation_space, gym.spaces.Box)
        old_space = self.observation_space
        self.observation_space = gym.spaces.Box(
            self.observation(old_space.low),
            self.observation(old_space.high),
            dtype=np.float32,
        )

    def observation(self, observation: Any) -> Any:
        new_obs = cv2.resize(observation, (IMAGE_SIZE, IMAGE_SIZE))
        new_obs = np.moveaxis(new_obs, 2, 0)  # (H, W, C) -> (C, H, W)
        return new_obs.astype(np.float32)


class Discriminator(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        # converts an image into a single number
        self.conv_pipe = nn.Sequential(
            nn.Conv2d(input_shape[0], DISCR_FILTERS, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(DISCR_FILTERS, DISCR_FILTERS * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(DISCR_FILTERS * 2, DISCR_FILTERS * 4, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(DISCR_FILTERS * 4, DISCR_FILTERS * 8, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(DISCR_FILTERS * 8),
            nn.ReLU(),
            nn.Conv2d(DISCR_FILTERS * 8, 1, kernel_size=4, stride=2, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.conv_pipe(x).view(-1)


class Generator(nn.Module):
    def __init__(self, output_shape):
        super().__init__()
        # deconvolves a latent vector into a (3, 64, 64) image
        self.pipe = nn.Sequential(
            nn.ConvTranspose2d(LATENT_VECTOR_SIZE, GENER_FILTERS * 8, kernel_size=4, stride=2, padding=0),
            nn.BatchNorm2d(GENER_FILTERS * 8),
            nn.ReLU(),
            nn.ConvTranspose2d(GENER_FILTERS * 8, GENER_FILTERS * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(GENER_FILTERS * 4),
            nn.ReLU(),
            nn.ConvTranspose2d(GENER_FILTERS * 4, GENER_FILTERS * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(GENER_FILTERS * 2),
            nn.ReLU(),
            nn.ConvTranspose2d(GENER_FILTERS * 2, GENER_FILTERS, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(GENER_FILTERS),
            nn.ReLU(),
            nn.ConvTranspose2d(GENER_FILTERS, output_shape[0], kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.pipe(x)


def iterate_batches(envs, batch_size=BATCH_SIZE):
    batch = [e.reset()[0] for e in envs]  # reset() returns (obs, info)
    env_gen = iter(lambda: random.choice(envs), None)

    while True:
        e = next(env_gen)
        obs, _, terminated, truncated, _ = e.step(e.action_space.sample())
        if np.mean(obs) > 0.01:  # skip (almost) black frames
            batch.append(obs)
        if len(batch) == batch_size:
            # normalize to [-1, 1]
            batch_np = np.array(batch, dtype=np.float32) * 2.0 / 255.0 - 1.0
            yield torch.from_numpy(batch_np)
            batch.clear()
        if terminated or truncated:
            e.reset()


if __name__ == "__main__":
    device = get_device()
    log.info("Using device: %s", device)

    envs = [InputWrapper(gym.make(name)) for name in ENV_NAMES]
    input_shape = envs[0].observation_space.shape

    net_discr = Discriminator(input_shape).to(device)
    net_gener = Generator(input_shape).to(device)

    objective = nn.BCELoss()
    gen_optimizer = optim.Adam(net_gener.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    dis_optimizer = optim.Adam(net_discr.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    writer = SummaryWriter()

    gen_losses, dis_losses = [], []
    iter_no = 0

    true_labels_v = torch.ones(BATCH_SIZE, device=device)
    fake_labels_v = torch.zeros(BATCH_SIZE, device=device)

    for batch_v in iterate_batches(envs):
        # fake samples, input is 4D: batch, latent, 1, 1
        gen_input_v = torch.randn(BATCH_SIZE, LATENT_VECTOR_SIZE, 1, 1, device=device)
        batch_v = batch_v.to(device)
        gen_output_v = net_gener(gen_input_v)

        # train discriminator
        dis_optimizer.zero_grad()
        dis_output_true_v = net_discr(batch_v)
        dis_output_fake_v = net_discr(gen_output_v.detach())
        dis_loss = objective(dis_output_true_v, true_labels_v) + objective(
            dis_output_fake_v, fake_labels_v
        )
        dis_loss.backward()
        dis_optimizer.step()
        dis_losses.append(dis_loss.item())

        # train generator
        gen_optimizer.zero_grad()
        dis_output_v = net_discr(gen_output_v)
        gen_loss_v = objective(dis_output_v, true_labels_v)
        gen_loss_v.backward()
        gen_optimizer.step()
        gen_losses.append(gen_loss_v.item())

        iter_no += 1
        if iter_no % REPORT_EVERY_ITER == 0:
            log.info(
                "Iter %d: gen_loss=%.3e, dis_loss=%.3e",
                iter_no, np.mean(gen_losses), np.mean(dis_losses),
            )
            writer.add_scalar("gen_loss", np.mean(gen_losses), iter_no)
            writer.add_scalar("dis_loss", np.mean(dis_losses), iter_no)
            gen_losses, dis_losses = [], []
        if iter_no % SAVE_IMAGE_EVERY_ITER == 0:
            writer.add_image("fake", vutils.make_grid(gen_output_v.data[:64], normalize=True), iter_no)
            writer.add_image("real", vutils.make_grid(batch_v.data[:64], normalize=True), iter_no)
