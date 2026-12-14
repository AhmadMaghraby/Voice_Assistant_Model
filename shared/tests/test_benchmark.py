import benchmark_latency as benchmark


def test_rows_and_table():
    row = benchmark.summary_row("intent", [1.0, 3.0, 2.0], "sentence")
    assert (row["median"], row["max"], row["calls"]) == (2.0, 3.0, 3)
    table = benchmark.format_table([row, benchmark.skipped_row("ASR", "model is\nnot here")])
    assert "2.00" in table and "not measured: model is not here" in table


def test_time_calls_counts_every_run():
    seen = []
    assert len(benchmark.time_calls(seen.append, ["a", "b"], runs=3)) == 6
    assert seen == ["a", "b"] * 3


def test_intent_and_assistant_are_measured_separately():
    rows = benchmark.measure_logic()
    assert [r["stage"] for r in rows] == ["intent", "assistant"]
    assert all(r["median"] > 0 and r["calls"] > 100 for r in rows)


def test_missing_model_is_reported_not_downloaded(monkeypatch):
    from model2_asr import AsrConfig
    monkeypatch.setattr("model1_vad.silero.SileroVad", lambda: (_ for _ in ()).throw(OSError("no VAD")))
    config = AsrConfig(model_path="nowhere")
    rows = benchmark.measure_speech(benchmark.generated_audio(1.0), config, runs=1)
    assert [r["stage"] for r in rows] == ["VAD", "ASR"]
    assert "no VAD" in rows[0]["skipped"] and "nowhere" in rows[1]["skipped"]
