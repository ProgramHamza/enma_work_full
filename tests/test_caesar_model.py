"""Caesar's input format, the cutting of frames into clips and the per-episode score."""
import pytest
import torch

pytest.importorskip("torchvision")

from caesar.model import (   # noqa: E402
    CLIP_FRAMES, IMAGE_SIZE, EpisodeAffectScorer, FastAffectCNN, camera_to_frames, score_clips, split_into_clips)


class MeanModel(torch.nn.Module):
    """Stands in for Caesar: 'valence' = mean of the clip, 'arousal' = minus that mean."""

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        mean = clips.flatten(1).mean(dim=1)
        return torch.stack([mean, -mean], dim=1)


def test_camera_frames_are_grey_resized_and_scaled_to_minus_one_one():
    rgba = torch.zeros(2, 256, 256, 4, dtype=torch.uint8)
    rgba[0, ..., :3] = 255          # white image
    frames = camera_to_frames(rgba)
    assert frames.shape == (2, *IMAGE_SIZE)
    assert torch.allclose(frames[0], torch.ones(IMAGE_SIZE)) and torch.allclose(frames[1], -torch.ones(IMAGE_SIZE))


def test_clips_do_not_overlap_and_leftover_frames_are_dropped():
    frames = torch.arange(40, dtype=torch.float32).view(40, 1, 1).expand(40, 2, 2)
    clips = split_into_clips(frames)
    assert [clip.shape[0] for clip in clips] == [CLIP_FRAMES, CLIP_FRAMES]
    assert clips[0][0, 0, 0] == 0 and clips[1][0, 0, 0] == 16 and clips[1][-1, 0, 0] == 31


def test_short_sequence_is_padded_with_its_last_frame():
    frames = torch.arange(5, dtype=torch.float32).view(5, 1, 1)
    (clip,) = split_into_clips(frames)
    assert clip.flatten().tolist() == [0, 1, 2, 3, 4] + [4] * 11
    assert split_into_clips(torch.zeros(0, 2, 2)) == []


def test_scoring_no_clips_returns_an_empty_result():
    assert score_clips(MeanModel(), [], "cpu").shape == (0, 2)


def test_episode_score_is_the_mean_over_its_clips():
    scorer = EpisodeAffectScorer(MeanModel(), "cpu")
    for value in [0.2] * 16 + [0.6] * 16 + [0.9] * 5:   # two full clips; the last 5 frames are not used
        scorer.add_frame(torch.full((4, 4), value))
    valence, arousal = scorer.result()
    assert valence == pytest.approx(0.4) and arousal == pytest.approx(-0.4)


def test_episode_shorter_than_one_clip_is_still_scored():
    scorer = EpisodeAffectScorer(MeanModel(), "cpu")
    scorer.add_frame(torch.full((4, 4), 0.5))
    assert scorer.result()[0] == pytest.approx(0.5)
    assert EpisodeAffectScorer(MeanModel(), "cpu").result() is None


def test_network_maps_a_clip_to_valence_and_arousal():
    torch.manual_seed(0)
    model = FastAffectCNN(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, CLIP_FRAMES, *IMAGE_SIZE))
    assert out.shape == (1, 2) and torch.isfinite(out).all()
    assert all(key.startswith("backbone.") for key in model.state_dict())
