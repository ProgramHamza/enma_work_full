"""The affective bonus and the avoidance term.

`reference_rollout_bonus` and `reference_avoidance` compute the same quantities with plain Python loops and
floats. The tests check that the modules give the same numbers to within float32 rounding.
"""
import pytest
import torch

pytest.importorskip("torchvision")   # imported by caesar.model

from ENMAmiddle.rewards.affect_bonus import (   # noqa: E402
    AFFECT_WEIGHT, bonus_from_affect, rollout_affect_bonus, subwindow_bounds)
from ENMAmiddle.rewards.avoidance import avoidance_reward   # noqa: E402


class StubCaesar(torch.nn.Module):
    """Stands in for Caesar: 'valence' = mean of the clip, 'arousal' = its standard deviation."""

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        flat = clips.flatten(1)
        return torch.stack([flat.mean(dim=1), flat.std(dim=1)], dim=1)


def reference_rollout_bonus(model, frames, num_steps, prev_v, prev_a):
    """Plain-loop reference: 3 subwindows, non-overlapping 16-frame clips, padding by the last frame."""
    num_envs, captured = frames.shape[0], frames.shape[1]
    sub_steps, sub_frames = num_steps // 3, max(1, captured // 3)
    step_bonus = torch.zeros(num_steps, num_envs)
    last_v, last_a = list(prev_v), list(prev_a)
    for sw in range(3):
        start = sw * sub_frames
        end = start + sub_frames if sw < 2 else captured
        sw_frames = frames[:, start:end]
        sw_v, sw_a = [0.0] * num_envs, [0.0] * num_envs
        for env in range(num_envs):
            env_frames = sw_frames[env]
            if env_frames.shape[0] < 16:
                env_frames = torch.cat([env_frames, env_frames[-1:].expand(16 - env_frames.shape[0], -1, -1)])
            clips = [env_frames[i:i + 16] for i in range(0, env_frames.shape[0] - 15, 16)]
            preds = model(torch.stack(clips))
            sw_v[env], sw_a[env] = preds[:, 0].mean().item(), preds[:, 1].mean().item()
        t_start = sw * sub_steps
        t_end = t_start + sub_steps if sw < 2 else num_steps
        for env in range(num_envs):
            level = sw_v[env] + sw_a[env]
            change = (sw_v[env] - last_v[env]) + (sw_a[env] - last_a[env])
            step_bonus[t_start:t_end, env] = 0.25 * (level + change) * 1.5
        last_v, last_a = sw_v, sw_a
    return step_bonus, last_v, last_a


def reference_avoidance(actions, dist, scenarios):
    motion = torch.norm(actions[:, :2], dim=1)
    is_static, is_close = scenarios != 4, dist < 1.8
    reward = torch.zeros_like(dist)
    reward[is_static & is_close] = motion[is_static & is_close] * 5.0
    reward[dist < 0.3] -= 8.0
    reward[(scenarios == 3) & is_close] += motion[(scenarios == 3) & is_close] * 5.0
    return reward


def test_affect_weight_is_the_beta_of_the_paper():
    assert AFFECT_WEIGHT == pytest.approx(0.375)


def test_bonus_combines_level_and_change():
    bonus = bonus_from_affect(torch.tensor([0.2]), torch.tensor([-0.1]), torch.tensor([0.1]), torch.tensor([0.0]))
    assert bonus.item() == pytest.approx(0.375 * ((0.2 - 0.1) + (0.2 - 0.1) + (-0.1 - 0.0)))


def test_subwindows_cover_the_rollout_and_the_last_takes_the_remainder():
    assert subwindow_bounds(200) == [(0, 66), (66, 132), (132, 200)]
    assert subwindow_bounds(50) == [(0, 16), (16, 32), (32, 50)]


@pytest.mark.parametrize("captured", [50, 10, 100])   # one clip per subwindow, padded clips, several clips
def test_rollout_bonus_equals_the_reference_loop(captured):
    torch.manual_seed(captured)
    num_envs, num_steps = 4, 200
    frames = torch.rand(num_envs, captured, 6, 8) * 2 - 1
    prev_v, prev_a = torch.rand(num_envs) - 0.5, torch.rand(num_envs) - 0.5

    result = rollout_affect_bonus(StubCaesar(), frames, num_steps, prev_v, prev_a, "cpu")
    expected_bonus, expected_v, expected_a = reference_rollout_bonus(
        StubCaesar(), frames, num_steps, prev_v.tolist(), prev_a.tolist())

    assert torch.allclose(result.step_bonus, expected_bonus, atol=1e-6)
    assert result.valence.tolist() == pytest.approx(expected_v, abs=1e-6)
    assert result.arousal.tolist() == pytest.approx(expected_a, abs=1e-6)
    per_subwindow = [expected_bonus[t].mean().item() for t in (0, 66, 132)]
    assert result.mean_bonus == pytest.approx(sum(per_subwindow) / 3, abs=1e-6)


def test_valence_and_arousal_carry_over_from_one_rollout_to_the_next():
    torch.manual_seed(1)
    num_envs, num_steps = 3, 200
    valence, arousal = torch.zeros(num_envs), torch.zeros(num_envs)
    expected_v, expected_a = [0.0] * num_envs, [0.0] * num_envs
    for _ in range(3):
        frames = torch.rand(num_envs, 50, 6, 8) * 2 - 1
        result = rollout_affect_bonus(StubCaesar(), frames, num_steps, valence, arousal, "cpu")
        expected_bonus, expected_v, expected_a = reference_rollout_bonus(
            StubCaesar(), frames, num_steps, expected_v, expected_a)
        assert torch.allclose(result.step_bonus, expected_bonus, atol=1e-6)
        valence, arousal = result.valence, result.arousal
    assert valence.tolist() == pytest.approx(expected_v, abs=1e-6)


def test_avoidance_term_equals_the_reference_arithmetic():
    torch.manual_seed(0)
    actions = torch.randn(200, 6)
    distance = torch.rand(200) * 3.0
    scenarios = torch.randint(0, 5, (200,))
    assert torch.equal(avoidance_reward(actions, distance, scenarios), reference_avoidance(actions, distance, scenarios))


def test_avoidance_term_cases():
    actions = torch.tensor([[0.3, 0.4, 0, 0, 0, 0]] * 5)   # planar correction of size 0.5
    distance = torch.tensor([1.0, 1.0, 1.0, 2.5, 0.2])
    scenarios = torch.tensor([4, 1, 3, 1, 4])               # navigation, stand, cross, stand (far), navigation (danger)
    reward = avoidance_reward(actions, distance, scenarios)
    assert reward.tolist() == pytest.approx([0.0, 2.5, 5.0, 0.0, -8.0])
