"""The affective reward of ENMA.

A rollout is split into `N_SUBWINDOWS` subwindows. For each subwindow k and each environment, Caesar predicts a
valence V_k and an arousal A_k from the frames of the person's first-person camera, and the bonus is

    R_affect,k = AFFECT_WEIGHT * [ (V_k + A_k) + (V_k - V_{k-1}) + (A_k - A_{k-1}) ]

It is added to every simulation step of that subwindow before the advantages are computed. The values of the
last subwindow are carried over to the next rollout as V_{k-1} and A_{k-1}.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from caesar.model import CLIP_FRAMES, score_clips, split_into_clips

# The camera output is read every 4 simulation steps (every 0.08 s). The camera sensor itself refreshes every
# 0.1 s (`update_period` in the environment), so about one frame in five repeats the previous image.
CAPTURE_EVERY_STEPS = 4
N_SUBWINDOWS = 3          # 200 steps -> 50 frames -> 3 subwindows of about one 16-frame clip each
LEVEL_AND_CHANGE_WEIGHT = 0.25
BONUS_GAIN = 1.5
AFFECT_WEIGHT = LEVEL_AND_CHANGE_WEIGHT * BONUS_GAIN   # 0.375, the beta of the paper


@dataclass(frozen=True)
class AffectBonus:
    step_bonus: torch.Tensor   # (steps, envs): bonus to add to the reward of every step
    valence: torch.Tensor      # (envs,): Caesar's valence in the last subwindow
    arousal: torch.Tensor      # (envs,): Caesar's arousal in the last subwindow
    mean_bonus: float          # mean bonus over subwindows and environments, for logging


def subwindow_bounds(total: int, parts: int = N_SUBWINDOWS) -> list[tuple[int, int]]:
    """Split `range(total)` into `parts` consecutive ranges; the last one takes the remainder."""
    size = max(1, total // parts)
    return [(k * size, (k + 1) * size if k < parts - 1 else total) for k in range(parts)]


def subwindow_affect(model: nn.Module, frames: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """Caesar's mean [valence, arousal] for every environment over one subwindow.

    `frames`: (envs, frames, height, width). Returns (envs, 2); zeros for an environment without frames.
    """
    clips, owner = [], []
    for env_index in range(frames.shape[0]):
        env_clips = split_into_clips(frames[env_index], CLIP_FRAMES)
        clips.extend(env_clips)
        owner.extend([env_index] * len(env_clips))
    affect = torch.zeros((frames.shape[0], 2))
    if not clips:
        return affect
    predictions = score_clips(model, clips, device)
    owner_index = torch.tensor(owner)
    counts = torch.zeros(frames.shape[0]).index_add_(0, owner_index, torch.ones(len(owner)))
    affect.index_add_(0, owner_index, predictions)
    return affect / counts.clamp(min=1.0).unsqueeze(1)


def bonus_from_affect(valence: torch.Tensor, arousal: torch.Tensor,
                      previous_valence: torch.Tensor, previous_arousal: torch.Tensor) -> torch.Tensor:
    """R_affect,k for every environment: the level of predicted affect plus its change since the last subwindow."""
    level = valence + arousal
    change = (valence - previous_valence) + (arousal - previous_arousal)
    return AFFECT_WEIGHT * (level + change)


def rollout_affect_bonus(model: nn.Module, frames: torch.Tensor, num_steps: int, previous_valence: torch.Tensor,
                         previous_arousal: torch.Tensor, device: torch.device | str) -> AffectBonus:
    """Affective bonus of one rollout.

    `frames`: (envs, captured_frames, height, width), grey, in [-1, 1].
    `previous_valence`, `previous_arousal`: (envs,), from the last subwindow of the previous rollout.
    """
    num_envs = frames.shape[0]
    step_bonus = torch.zeros((num_steps, num_envs))
    valence, arousal = previous_valence, previous_arousal
    subwindow_means = []
    frame_bounds = subwindow_bounds(frames.shape[1])
    step_bounds = subwindow_bounds(num_steps)
    for (frame_start, frame_end), (step_start, step_end) in zip(frame_bounds, step_bounds):
        affect = subwindow_affect(model, frames[:, frame_start:frame_end], device)
        bonus = bonus_from_affect(affect[:, 0], affect[:, 1], valence, arousal)
        step_bonus[step_start:step_end] = bonus
        subwindow_means.append(float(bonus.mean()))
        valence, arousal = affect[:, 0], affect[:, 1]
    return AffectBonus(step_bonus=step_bonus, valence=valence, arousal=arousal,
                       mean_bonus=sum(subwindow_means) / len(subwindow_means))
