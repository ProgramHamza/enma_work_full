"""Caesar: the student network that predicts valence and arousal from a 16-frame clip.

One definition of the network and of its input format, shared by the training loop of ENMA
(`src/ENMAmiddle/training/train_enma.py`), the evaluation script (`tests/evaluation/run_evaluation.py`) and the Caesar
trainer (`src/caesar/train_caesar.py`).

Input:  (batch, 16, 180, 320) float32 grey frames with values in [-1, 1]
Output: (batch, 2) = [valence, arousal], each roughly in [-1, 1]
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

IMAGE_SIZE = (180, 320)   # (height, width) of one frame
CLIP_FRAMES = 16          # frames per clip
SCORING_BATCH = 16        # clips per forward pass when scoring


class FastAffectCNN(nn.Module):
    """torchvision `r3d_18` with the last layer replaced by a 2-value regression head."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        from torchvision.models.video import R3D_18_Weights, r3d_18

        self.backbone = r3d_18(weights=R3D_18_Weights.KINETICS400_V1 if pretrained else None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 2)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        # r3d_18 expects (batch, 3, frames, height, width): add a channel axis and repeat grey to 3 channels
        return self.backbone(clips.unsqueeze(1).repeat(1, 3, 1, 1, 1))


def load_caesar(checkpoint: Path, device: torch.device | str) -> FastAffectCNN:
    """Load Caesar from a checkpoint that holds the raw state_dict."""
    model = FastAffectCNN(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def camera_to_frames(rgb: torch.Tensor) -> torch.Tensor:
    """Camera output (envs, height, width, 3 or 4) with values 0-255 -> grey frames (envs, 180, 320) in [-1, 1]."""
    import torchvision.transforms.functional as TF

    grey = rgb[..., :3].permute(0, 3, 1, 2).float().div(255.0).mean(dim=1)   # drop alpha, average the channels
    grey = grey * 2.0 - 1.0
    return TF.resize(grey.unsqueeze(1), list(IMAGE_SIZE)).squeeze(1)


def split_into_clips(frames: torch.Tensor, clip_frames: int = CLIP_FRAMES) -> list[torch.Tensor]:
    """Cut (frames, height, width) into non-overlapping clips of `clip_frames` frames.

    A sequence shorter than one clip is padded by repeating its last frame, so it still gives one clip.
    Frames left over after the last full clip are not used. An empty sequence gives no clip.
    """
    count = frames.shape[0]
    if count == 0:
        return []
    if count < clip_frames:
        padding = frames[-1:].expand(clip_frames - count, -1, -1)
        return [torch.cat([frames, padding], dim=0)]
    return [frames[start:start + clip_frames] for start in range(0, count - clip_frames + 1, clip_frames)]


def score_clips(model: nn.Module, clips: list[torch.Tensor], device: torch.device | str,
                batch_size: int = SCORING_BATCH) -> torch.Tensor:
    """Run Caesar on a list of clips. Returns (clips, 2) = [valence, arousal] on the CPU."""
    if not clips:
        return torch.zeros((0, 2))
    predictions = []
    with torch.no_grad():
        for start in range(0, len(clips), batch_size):
            batch = torch.stack(clips[start:start + batch_size]).to(device)
            predictions.append(model(batch).cpu())
    return torch.cat(predictions, dim=0)


class EpisodeAffectScorer:
    """Mean valence and arousal of one evaluation episode.

    Frames are added one at a time; every 16 frames form a clip that is scored at once, so the frames of a long
    episode never have to be held in memory. The episode score is the mean over its clips.
    """

    def __init__(self, model: nn.Module, device: torch.device | str) -> None:
        self.model = model
        self.device = device
        self.pending: list[torch.Tensor] = []
        self.clip_scores: list[torch.Tensor] = []

    def add_frame(self, frame: torch.Tensor) -> None:
        """`frame`: (180, 320) grey frame in [-1, 1]."""
        self.pending.append(frame.cpu())
        if len(self.pending) == CLIP_FRAMES:
            self.clip_scores.append(score_clips(self.model, [torch.stack(self.pending)], self.device)[0])
            self.pending = []

    def result(self) -> tuple[float, float] | None:
        """(valence, arousal) of the episode, or None if no frame was added."""
        scores = list(self.clip_scores)
        if not scores and self.pending:   # episode shorter than one clip: pad it
            scores = [score_clips(self.model, split_into_clips(torch.stack(self.pending)), self.device)[0]]
        if not scores:
            return None
        mean = torch.stack(scores).mean(dim=0)
        return float(mean[0]), float(mean[1])
