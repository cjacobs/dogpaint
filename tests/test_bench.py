from dogpaint.bench import time_fn


def test_time_fn_counts_and_orders():
    calls = []
    t = time_fn(lambda: calls.append(1), name="noop", runs=5, warmup=2, backend="none", tag="x")
    assert len(calls) == 7
    assert t.runs == 5
    assert t.min_ms <= t.median_ms <= t.p90_ms
    assert t.row()["tag"] == "x"
