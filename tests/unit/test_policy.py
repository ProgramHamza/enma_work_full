"""The spiking actor, the critic and the Gaussian policy."""
import pytest
import torch

pytest.importorskip("snntorch")

from ENMAmiddle.model.enma_policy import ENMAPolicy   # noqa: E402
from ENMAmiddle.model.enma_snn import ACTION_BOUNDS, ENMACritic, ENMASNN   # noqa: E402

# Keys every ENMA checkpoint holds. snnTorch adds a few buffers per LIF layer whose names depend on its version.
REQUIRED_STATE_KEYS = {
    "log_std",
    *(f"actor.fc{i}.{part}" for i in range(1, 5) for part in ("weight", "bias")),
    *(f"actor.lif{i}.beta" for i in range(1, 5)),
    "actor.fc_out.weight", "actor.fc_out.bias",
    *(f"critic.net.{i}.{part}" for i in (0, 2, 4, 6) for part in ("weight", "bias")),
}


def test_actor_output_has_six_bounded_corrections():
    torch.manual_seed(0)
    actor = ENMASNN(num_envs=5)
    out = actor(torch.randn(5, 12) * 50.0)
    assert out.shape == (5, 6)
    assert torch.all(out.abs() <= torch.tensor(ACTION_BOUNDS) + 1e-6)


def test_critic_returns_one_value_per_observation():
    assert ENMACritic()(torch.zeros(7, 12)).shape == (7, 1)


def test_state_dict_holds_the_checkpoint_keys_and_no_action_bounds():
    keys = set(ENMAPolicy(device="cpu").state_dict())
    assert REQUIRED_STATE_KEYS <= keys
    assert all(key.startswith(("actor.fc", "actor.lif", "critic.net.")) or key == "log_std" for key in keys)


def test_membrane_potentials_persist_between_calls_and_reset_per_environment():
    torch.manual_seed(0)
    actor = ENMASNN(num_envs=3)
    actor(torch.randn(3, 12))
    assert actor.mem1.abs().sum() > 0
    actor.reset(torch.tensor([1]))
    assert actor.mem1[1].abs().sum() == 0 and actor.mem4[1].abs().sum() == 0
    assert actor.mem1[0].abs().sum() > 0
    actor.reset()
    assert all(m.abs().sum() == 0 for m in (actor.mem1, actor.mem2, actor.mem3, actor.mem4))


def test_same_observation_gives_same_action_after_a_reset():
    torch.manual_seed(0)
    actor = ENMASNN(num_envs=2)
    obs = torch.randn(2, 12)
    first = actor(obs)
    actor.reset()
    assert torch.equal(first, actor(obs))


def test_deterministic_action_is_the_actor_mean_and_sampling_adds_noise():
    torch.manual_seed(0)
    policy = ENMAPolicy(num_envs=4, device="cpu")
    obs = torch.randn(4, 12)
    mean = policy.act(obs, deterministic=True)
    policy.reset()
    assert torch.equal(mean, policy.actor(obs))
    policy.reset()
    assert not torch.equal(mean, policy.act(obs))


def test_log_probability_of_a_sampled_action_matches_evaluate():
    torch.manual_seed(0)
    policy = ENMAPolicy(num_envs=4, device="cpu")
    obs = torch.randn(4, 12)
    action, log_prob, value = policy.act_and_evaluate(obs)
    policy.reset()
    new_log_prob, new_value, entropy = policy.evaluate(obs, action)
    assert torch.allclose(log_prob, new_log_prob, atol=1e-5)
    assert torch.allclose(value, new_value, atol=1e-6)
    assert entropy.shape == (4,)


def test_non_finite_observations_do_not_produce_non_finite_actions():
    policy = ENMAPolicy(num_envs=1, device="cpu")
    obs = torch.tensor([[float("nan"), float("inf"), -float("inf")] + [0.0] * 9])
    assert torch.isfinite(policy.act(obs, deterministic=True)).all()
