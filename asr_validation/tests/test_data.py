import io
import tarfile

import pytest

from asr_validation import data

LOCKED = "297aa7a14d36f5e8704a7e3da970328fc8d1cc6ab78151e87367a234bb3ea0ce"


def test_the_split_is_locked():
    """If this fails, restore splits.json: the final set must never change."""
    splits = data.load_splits()
    assert data.fingerprint(splits) == LOCKED
    assert {part: {name: len(ids) for name, ids in sets.items()} for part, sets in splits.items()} == {
        part: {"mixed": 150, "msa": 60, "english": 60} for part in ("dev", "final")}
    for name in data.SETS:
        assert not set(splits["dev"][name]) & set(splits["final"][name])


def test_used_clips_and_shared_sentences_stay_out_of_final():
    perle = {f"p{i}": "text" for i in range(20)}
    fleurs = {"msa": {f"f{i}": (str(i // 2), "text") for i in range(40)}}  # each sentence twice
    seen = {"p1", "p2", "f3"}
    splits = data.make_splits(perle, fleurs, seen)
    assert not seen & {i for ids in splits["final"].values() for i in ids}
    assert seen <= {i for ids in splits["dev"].values() for i in ids}
    sentences = [{fleurs["msa"][i][0] for i in splits[part]["msa"]} for part in ("dev", "final")]
    assert not sentences[0] & sentences[1]
    assert splits == data.make_splits(perle, fleurs, seen)


def test_extract_takes_only_what_is_missing(tmp_path):
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("test/1.wav", "test/2.wav"):
            info = tarfile.TarInfo(name)
            info.size = 3
            tar.addfile(info, io.BytesIO(b"abc"))
    data.extract(archive, {"1.wav"}, tmp_path / "out")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["1.wav"]
    with pytest.raises(ValueError, match="1 files not found"):
        data.extract(archive, {"1.wav", "9.wav"}, tmp_path / "out")
