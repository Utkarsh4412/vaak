from benchmarks.evaluation import edits, normalize, pooled, score


def test_unicode_normalization_retains_devanagari_marks_and_digits():
    assert normalize("  नमस्ते, WORLD! १२३  ") == "नमस्ते world १२३"
    assert normalize("one\ntwo") == "one two"


def test_edit_counts_include_empty_and_inserted_output():
    counts = edits(["a", "b", "c"], ["a", "x", "c", "d"])
    assert (counts["errors"], counts["substitutions"], counts["insertions"]) == (2, 1, 1)
    assert score("one two", "")["wer"]["deletions"] == 2
    assert score("", "extra")["wer"]["rate"] is None


def test_pooled_rate_uses_reference_denominators_and_keeps_failed_empty_clip():
    rows = [score("one two three", "one two three"), score("four", "")]
    result = pooled(rows, "wer")
    assert result["rate"] == 0.25
    assert result["reference_units"] == 4
    assert result["clip_bootstrap_95_interval"] == [0.0, 1.0]
