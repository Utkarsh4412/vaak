from benchmarks.report_barge_in import observation, report


def sample(repeat, interrupted, active_until_ms):
    return {
        "repeat": repeat,
        "interrupted": interrupted,
        "status": "observed",
        "interrupt_speech_onset_ns": 1_000_000_000,
        "observation_end_ns": 7_000_000_000,
        "playout_underflows": 0,
        "device_callbacks": [
            {
                "dac_start_ns": 1_000_000_000 + int(active_until_ms * 1e6),
                "frames": 960,
                "active_last": 0,
            }
        ],
    }


def test_window_limit_is_censored_and_never_reported_as_an_actual_stop():
    row = sample(0, False, 5980)
    result = observation(row)
    assert result["right_censored"]
    assert result["observed_stop_ms"] is None
    assert result["last_observed_activity_ms"] == 5980


def test_earlier_stop_can_be_proven_against_a_censored_control():
    rows = [sample(0, False, 5980), sample(0, True, 600)]
    result = report(rows, 1000)
    assert result["qualified_cancellations"] == 1
    assert result["target_met_pairs"] == 1
    assert result["p95_ms"] == 600
    rows[1]["playout_underflows"] = 1
    assert report(rows, 1000)["qualified_cancellations"] == 0
