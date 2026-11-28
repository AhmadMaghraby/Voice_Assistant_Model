import pytest

from finetuning import dataset, split


def keys(path):
    return {dataset.same_text_key(t) for _, _, t in dataset.load_prompts(path)}


def test_test_sentences_are_new():
    test = dataset.load_prompts(dataset.TEST_PROMPTS_FILE)
    assert {p[1] for p in test} == set(dataset.TYPES)
    assert len(keys(dataset.TEST_PROMPTS_FILE)) == len(test)
    assert not keys(dataset.TEST_PROMPTS_FILE) & keys(dataset.PROMPTS_FILE)
    assert not {p[0] for p in test} & {p[0] for p in dataset.load_prompts()}


def test_speaker_gets_the_right_sentences():
    speakers = dataset.load_speakers()
    assert set(speakers.values()) == set(dataset.SPLITS)
    assert dataset.prompts_file("spk01", speakers) == dataset.PROMPTS_FILE
    assert dataset.prompts_file("spk02", speakers) == dataset.TEST_PROMPTS_FILE
    with pytest.raises(ValueError):
        dataset.prompts_file("spk99", speakers)


def test_split_by_speaker_without_leaks(tmp_path):
    def row(speaker, n, text, exists=True):
        name = dataset.file_name(speaker, n)
        if exists:
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).touch()
        return {"file": name, "speaker": speaker, "type": "mixed", "text": text}

    speakers = {"a": "train", "b": "val", "c": "test"}
    rows = [row("a", 1, "x"), row("b", 1, "x"), row("c", 1001, "secret"),
            row("c", 1, "x"), row("a", 1001, "Secret."), row("a", 2, "y", exists=False)]
    splits, left_out = split.split_rows(rows, speakers, {"secret"}, tmp_path)
    assert splits == {"train": rows[:1], "val": rows[1:2], "test": rows[2:3]}
    assert sum(left_out.values()) == 3
    with pytest.raises(ValueError):
        split.split_rows([row("zz", 1, "x")], speakers, set(), tmp_path)
