import numpy as np
import pytest

from shared.audio import (
    AudioValidationError,
    PreprocessConfig,
    convert_audio,
    preprocess_audio,
    validate_audio,
)


def test_validate_audio_returns_contiguous_mono_float32():
    audio = np.array([[0.25, 0.75], [-0.25, -0.75]], dtype=np.float64)
    result = validate_audio(audio)
    assert result.dtype == np.float32
    assert result.ndim == 1 and result.flags.c_contiguous
    np.testing.assert_allclose(result, [0.5, -0.5])


@pytest.mark.parametrize("audio", [np.array([]), np.array([np.nan]), np.zeros((3, 0))])
def test_validate_audio_rejects_unusable_input(audio):
    with pytest.raises(AudioValidationError):
        validate_audio(audio)


def test_convert_audio_rejects_invalid_target_rate():
    with pytest.raises(AudioValidationError, match="target sample rate"):
        convert_audio(np.zeros(10, dtype=np.float32), 16000, 0)


def test_preprocessing_is_opt_in_and_preserves_source():
    audio = np.array([0.25, -0.5], dtype=np.float32)
    unchanged = preprocess_audio(audio, source="microphone")
    assert unchanged.source == "microphone"
    assert unchanged.preprocessing_applied == []
    np.testing.assert_array_equal(unchanged.samples, audio)


def test_normalization_target_is_validated():
    with pytest.raises(ValueError, match="target_peak"):
        preprocess_audio(np.ones(100, dtype=np.float32), PreprocessConfig(normalize=True, target_peak=1.5))
