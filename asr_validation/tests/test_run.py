"""Resuming, the choice on dev and the lock of the final set, without models or downloads."""
import json

import numpy as np
import pytest

from asr_validation import run
from asr_validation.data import Clip
from asr_validation.report import third_script, write_report
from asr_validation.systems import MODELS, System
from shared.contracts import SAMPLE_RATE

TEXT = "one two three four"


class FakeNoise:
    def __init__(self, root, split):
        pass

    def padded(self, clip):
        return np.pad(np.full(SAMPLE_RATE, 0.1, np.float32), SAMPLE_RATE)

    def make(self, clip, condition):
        return self.padded(clip)

    def noise_only(self):
        return {"PLACE": np.zeros(SAMPLE_RATE, np.float32)}


class FakeSilero:
    calls = 0

    def reset(self):
        pass

    def prob(self, chunk):
        FakeSilero.calls += 1
        return float(np.abs(chunk).max() > 0.05)


@pytest.fixture
def bench(tmp_path, monkeypatch):
    clips = [Clip(name, f"{name}{i}", None, TEXT) for name in run.data.SETS for i in range(6)]
    heard = {"egyptian-turbo": "one two", "large-v3": TEXT, "cohere-2": "one"}
    asked = []

    def load_asr(root, system):
        asked.append(system.name)
        if system.model not in heard:
            raise RuntimeError("no memory")
        return lambda audio: heard[system.model]

    monkeypatch.setattr(run.data, "load_clips", lambda root, split: clips)
    monkeypatch.setattr(run, "NoiseMaker", FakeNoise)
    monkeypatch.setattr(run, "load_asr", load_asr)
    monkeypatch.setattr(run, "free_memory", lambda: None)
    monkeypatch.setattr("model1_vad.silero.SileroVad", FakeSilero)
    made = run.Bench(tmp_path, "dev", conditions=("clean", "demand_5"))
    made.asked, made.heard = asked, heard
    return made


def results(bench, system=System()):
    return bench.root / "results" / "dev" / f"{system.name}.jsonl"


def test_an_interrupted_run_continues(bench):
    full = bench.rows(System())
    assert len(full) == 18 * 2 + 1
    path = results(bench)
    lines = path.read_text(encoding="utf-8").split("\n")
    path.write_text("\n".join(lines[:10]) + "\n" + lines[10][:20], encoding="utf-8")  # cut line
    again = bench.rows(System())
    key = lambda r: (r["set"], r["id"], r["condition"])
    assert sorted(map(key, again)) == sorted(map(key, full))
    bench.rows(System())
    assert len(run.read_rows(path)) == len(full) and len(bench.asked) == 2


def test_the_better_model_is_kept_and_a_broken_one_does_not_stop(bench):
    log = []
    best = run.choose(bench, System(), [System(model="qwen3-asr-1.7b"), System(model="large-v3")], log)
    assert best.model == "large-v3"
    assert [entry["keep"] for entry in log] == [False, True] and "no memory" in log[0]["why"]


def test_worse_on_clean_is_out_before_the_noise_runs(bench):
    log = []
    assert run.choose(bench, System(), [System(model="cohere-2")], log) == System()
    assert "worse on clean" in log[0]["why"]
    assert {r["condition"] for r in run.read_rows(results(bench, System(model="cohere-2")))} == {"clean"}


def test_the_same_result_is_not_an_improvement(bench):
    old = bench.rows(System())
    assert run.judge(old, old)["why"] == "not clearly better in noise"


def test_text_on_noise_alone_is_a_reason_against(bench):
    old, new = bench.rows(System()), bench.rows(System(model="large-v3"))
    new = [{**r, "text": "thank you for watching"} if r["set"] == "noise" else r for r in new]
    verdict = run.judge(old, new)
    assert not verdict["keep"] and "noise alone" in verdict["why"]


def test_time_limit_keeps_what_is_done(bench):
    bench.deadline = 0
    with pytest.raises(SystemExit) as stopped:
        bench.rows(System())
    assert stopped.value.code == run.TIME_IS_UP
    assert len(run.read_rows(results(bench))) == 1


def test_the_final_set_takes_one_system_only(bench):
    def choice(system):
        (bench.root / "choice.json").write_text(json.dumps(
            {"chosen": json.loads(system.to_json()), "name": system.name, "log": []}))

    choice(System(model="large-v3"))
    run.run_final(bench)
    run.run_final(bench)  # continuing the same one is allowed
    assert len(bench.asked) == 2
    assert "large-v3" in write_report(bench.root).read_text(encoding="utf-8")
    choice(System(model="cohere-2"))
    with pytest.raises(SystemExit, match="only once"):
        run.run_final(bench)


def test_the_final_set_is_never_run_in_part():
    with pytest.raises(SystemExit):
        run.parse_args(["final", "--limit", "5"])


def test_remembered_probabilities_are_those_of_the_model():
    class Counter:
        def reset(self):
            self.total = 0

        def prob(self, chunk):  # depends on everything before, like Silero
            self.total += float(chunk[0])
            return self.total

    vad = run.RememberingVad(Counter())
    for numbers in ([1, 2, 3], [1, 2, 3], [1, 2, 9, 4], [5]):
        vad.reset()
        heard = [vad.prob(np.array([n], np.float32)) for n in numbers]
        assert heard == list(np.cumsum(numbers))


def test_licenses_and_third_scripts():
    assert {source.license for source in MODELS.values()} <= {"MIT", "Apache-2.0"}
    assert third_script("привет") and not third_script("هات الـ clamp é 5")
