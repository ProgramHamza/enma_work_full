"""Generalised Advantage Estimation and the rollout buffer."""
import pytest
import torch

from ENMAmiddle.training.gae import compute_gae
from ENMAmiddle.training.rollout_buffer import RolloutBuffer

GAMMA, LAM = 0.99, 0.95


def filled_buffer(rewards, values, dones) -> RolloutBuffer:
    buffer = RolloutBuffer()
    for reward, value, done in zip(rewards, values, dones):
        buffer.add(torch.zeros(1, 12), torch.zeros(1, 6), torch.zeros(1), torch.tensor([value]),
                   torch.tensor([reward]), torch.tensor([done]))
    return buffer


def test_gae_matches_the_hand_computed_recursion():
    rewards, values, last_value = [1.0, 2.0, 3.0], [0.5, 0.4, 0.3], 0.2
    buffer = filled_buffer(rewards, values, [False, False, False])
    returns, advantages = compute_gae(buffer, torch.tensor([last_value]), gamma=GAMMA, lam=LAM)

    delta2 = rewards[2] + GAMMA * last_value - values[2]
    delta1 = rewards[1] + GAMMA * values[2] - values[1]
    delta0 = rewards[0] + GAMMA * values[1] - values[0]
    adv2 = delta2
    adv1 = delta1 + GAMMA * LAM * adv2
    adv0 = delta0 + GAMMA * LAM * adv1
    assert advantages.flatten().tolist() == pytest.approx([adv0, adv1, adv2], rel=1e-5)
    assert returns.flatten().tolist() == pytest.approx([adv0 + values[0], adv1 + values[1], adv2 + values[2]], rel=1e-5)


def test_gae_does_not_bootstrap_across_an_episode_end():
    buffer = filled_buffer([1.0, 5.0], [0.5, 0.4], [True, False])
    _, advantages = compute_gae(buffer, torch.tensor([10.0]), gamma=GAMMA, lam=LAM)
    assert advantages[0].item() == pytest.approx(1.0 - 0.5)   # reward - value, nothing from the next episode


def test_minibatches_cover_every_transition_once():
    buffer = RolloutBuffer()
    steps, envs = 10, 7
    for step in range(steps):
        obs = torch.full((envs, 12), float(step))
        buffer.add(obs, torch.zeros(envs, 6), torch.zeros(envs), torch.zeros(envs), torch.zeros(envs),
                   torch.zeros(envs, dtype=torch.bool))
    returns = torch.arange(steps * envs, dtype=torch.float32).reshape(steps, envs)
    batches = list(buffer.minibatches(returns, returns.clone(), batch_size=16))
    assert [len(batch.obs) for batch in batches] == [16, 16, 16, 16, 6]
    seen = torch.cat([batch.return_ for batch in batches]).sort().values
    assert torch.equal(seen, torch.arange(steps * envs, dtype=torch.float32))


def test_clear_empties_the_buffer():
    buffer = filled_buffer([1.0], [0.5], [False])
    buffer.clear()
    assert not buffer.rewards and not buffer.obs
