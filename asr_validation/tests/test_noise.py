import numpy as np
import pytest
import soundfile as sf

from asr_validation import noise
from asr_validation.data import Clip
from shared.contracts import SAMPLE_RATE

RNG = np.random.default_rng(0)


@pytest.fixture
def maker(tmp_path):
    (tmp_path / "noise").mkdir()
    for name in (*noise.PLACES["dev"], "babble_dev"):
        sf.write(tmp_path / "noise" / f"{name}.wav", RNG.normal(0, 0.05, 70 * SAMPLE_RATE), SAMPLE_RATE)
    return noise.NoiseMaker(tmp_path, "dev")


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, 0.1 * np.sin(np.arange(2 * SAMPLE_RATE) / 5), SAMPLE_RATE, subtype="FLOAT")
    return Clip("mixed", "a", path, "text")


@pytest.mark.parametrize("snr", noise.SNRS)
def test_the_noise_has_the_wanted_level(maker, clip, snr):
    clean, mixed = maker.make(clip, "clean"), maker.make(clip, f"demand_{snr}")
    assert len(clean) == len(mixed) == 4 * SAMPLE_RATE  # one second more on each side
    level = 20 * np.log10(noise.speech_rms(clean) / noise.rms(mixed - clean))
    assert level == pytest.approx(snr, abs=0.1)


def test_the_same_condition_gives_the_same_audio(maker, clip):
    assert np.array_equal(maker.make(clip, "babble_5"), maker.make(clip, "babble_5"))


def test_a_loud_mix_does_not_clip():
    loud = noise.mix(np.full(1000, 0.9, np.float32), np.ones(1000, np.float32), 0, 0.9)
    assert np.abs(loud).max() <= 0.991


def test_dev_and_final_have_different_noise():
    assert not set(noise.PLACES["dev"]) & set(noise.PLACES["final"])
    assert set(noise.PLACES["dev"] + noise.PLACES["final"]) == set(noise.DEMAND_MD5)
