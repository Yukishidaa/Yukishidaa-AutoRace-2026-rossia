"""One-step contextual bandit with clipped policy updates, no simulator privileges."""

import argparse
import torch
from torch import nn
import numpy as np
from pace import ACTIONS


def train(path):
    torch.manual_seed(121)
    torch.set_num_threads(1)
    net = nn.Sequential(
        nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, len(ACTIONS))
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    actions = torch.tensor(ACTIONS, dtype=torch.float32)
    for iteration in range(500):
        rand = torch.rand((3, 1024))
        brake = (rand[2] < 0.2).float()
        x = 0.045 + rand[0] * (0.475 - 0.36 * brake)
        y = 0.04 + 0.18 * rand[1]
        features = torch.stack((x * 4, y * 6, brake), dim=1)
        with torch.no_grad():
            policy = torch.distributions.Categorical(logits=net(features))
            index = policy.sample()
            old = policy.log_prob(index)
            speed, yaw = actions[index].T
            # Short local approximation: lateral displacement plus rotation of the nose.
            t = ((x - 0.065) / (0.12 * speed + 0.02)).clamp(0.15, 1.15)
            clearance = y + yaw * t * (0.065 + 0.06 * speed * t)
            risk = ((0.15 - clearance) / 0.06).clamp(0, 2)
            near = ((0.42 - x) / 0.26).clamp(0, 1)
            reward = (
                -near * (risk**2 + speed**2 * ((0.16 - y) / 0.08).clamp(0, 1))
                - 0.8 * (1 - speed) ** 2
                - 3 * yaw**2
            )
            reward = torch.where(brake.bool(), -3 * speed**2 + 2 * yaw, reward)
            adv = (reward - reward.mean()) / (reward.std() + 1e-6)
        for _ in range(4):
            policy = torch.distributions.Categorical(logits=net(features))
            ratio = torch.exp(policy.log_prob(index) - old)
            loss = (
                -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                - 0.025 * policy.entropy().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    arrays = {}
    for i, layer in enumerate([net[0], net[2], net[4]]):
        arrays[f"w{i}"] = layer.weight.detach().numpy()
        arrays[f"b{i}"] = layer.bias.detach().numpy()
    np.savez(path, **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true", required=True)
    p.add_argument("output")
    train(p.parse_args().output)
