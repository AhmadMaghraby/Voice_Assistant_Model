import numpy as np
import pytest

from finetuning import dataset
from finetuning.merge import merge

AUDIO = (0.3 * np.sin(np.linspace(0, 2000, 16000))).astype(np.float32)


def test_merge_adds_once_and_keeps_what_is_there(tmp_path):
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    dataset.save_recording(mine, "spk01", (1, "mixed", "a"), AUDIO)
    dataset.save_recording(theirs, "spk02", (1001, "msa", "b"), AUDIO)
    assert merge(theirs, mine) == 1
    assert merge(theirs, mine) == 0
    assert [r["speaker"] for r in dataset.read_metadata(mine)] == ["spk01", "spk02"]


def test_conflict_changes_nothing(tmp_path):
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    dataset.save_recording(mine, "spk01", (1, "mixed", "a"), AUDIO)
    dataset.save_recording(theirs, "spk02", (1001, "msa", "b"), AUDIO)
    dataset.save_recording(theirs, "spk01", (1, "mixed", "a"), AUDIO * 0.5)
    before = (mine / "metadata.csv").read_bytes()
    with pytest.raises(ValueError):
        merge(theirs, mine)
    assert (mine / "metadata.csv").read_bytes() == before
    assert not (mine / dataset.file_name("spk02", 1001)).exists()
