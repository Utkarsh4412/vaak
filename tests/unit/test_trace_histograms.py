from vaak.tracing import TraceStore


def test_histogram_observes_a_stage_once_and_uses_saved_timestamps():
    store = TraceStore()
    store.record("turn", "session", "en", "stt_start")
    store.record("turn", "session", "en", "stt_final")
    store.record("turn", "session", "en", "stt_final")
    rows = store.snapshot()
    duration = (rows[1]["monotonic_ns"] - rows[0]["monotonic_ns"]) / 1e9
    metrics = store.metrics()
    assert 'vaak_stage_duration_seconds_count{stage="stt"} 1\n' in metrics
    assert f'vaak_stage_duration_seconds_sum{{stage="stt"}} {duration}\n' in metrics
    assert 'vaak_stage_duration_seconds_bucket{stage="stt",le="+Inf"} 1\n' in metrics
    assert "trace_id=" not in metrics
    assert "session_id=" not in metrics


def test_trace_state_and_raw_memory_are_bounded_with_visible_evictions():
    store = TraceStore(max_events=2, max_trace_states=2)
    for identifier in ("first", "second", "third"):
        store.record(identifier, identifier, "en", "audio_in")
    assert len(store.snapshot()) == 2
    assert len(store.trace_states) == 2
    assert 'vaak_events_total{event="trace_state_evicted"} 1\n' in store.metrics()
