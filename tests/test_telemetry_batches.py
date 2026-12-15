"""Live collection and replay share batches without inventing observations."""

from datetime import datetime, timedelta, timezone
from io import StringIO
import json
import sys
from types import SimpleNamespace

import pytest

from santlib import telemetry


def _event(second=0):
    return {
        "host": "demo-host",
        "timestamp": (
            datetime(2026, 12, 14, tzinfo=timezone.utc)
            + timedelta(seconds=second)
        ).isoformat(),
        "cpu": float(second % 100),
        "memory": 42.0,
        "process_list": ["python", "worker"],
        "os": {"name": "Linux", "version": "6.8", "architecture": "x86_64"},
    }


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.waits = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


def test_replay_is_lazy_and_keeps_multiple_minutes_in_order(monkeypatch):
    def no_collection(*args, **kwargs):
        pytest.fail("Replay must not inspect the current machine")

    monkeypatch.setattr(telemetry, "collect_telemetry_snapshot", no_collection)
    monkeypatch.setattr(telemetry, "time", SimpleNamespace(
        monotonic=no_collection, sleep=no_collection,
    ))
    seen = []

    def record(second):
        seen.append(second)
        return _event(second)

    source = (record(second) for second in range(120))
    batches = telemetry.iter_telemetry_batches(replay=source)
    assert seen == []
    first = next(batches)
    assert seen == list(range(60))
    assert first == [_event(second) for second in range(60)]
    second = next(batches)
    assert second == [_event(second) for second in range(60, 120)]
    with pytest.raises(StopIteration):
        next(batches)


def test_replay_copies_mutable_fields_and_preserves_crafted_changes():
    events = [_event(second) for second in range(60)]
    events[30]["process_list"].append("suspicious_process")
    events[30]["cpu"] = 99.0
    batch = next(telemetry.iter_telemetry_batches(replay=events))
    assert batch == events
    events[0]["process_list"].append("changed_after_replay")
    batch[1]["os"]["name"] = "changed_in_output"
    assert "changed_after_replay" not in batch[0]["process_list"]
    assert events[1]["os"]["name"] == "Linux"
    assert batch[30]["process_list"][-1] == "suspicious_process"
    assert batch[30]["cpu"] == 99.0


def test_replay_rejects_partial_batch_instead_of_padding():
    batches = telemetry.iter_telemetry_batches(
        replay=[_event(second) for second in range(61)],
    )
    assert len(next(batches)) == 60
    with pytest.raises(ValueError):
        next(batches)


def test_empty_replay_does_not_switch_to_live_collection(monkeypatch):
    monkeypatch.setattr(telemetry, "collect_telemetry_snapshot", lambda **kwargs: (
        pytest.fail("An empty replay must not collect live data")
    ))
    assert list(telemetry.iter_telemetry_batches(replay=[])) == []


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_batch_size_rejected(batch_size):
    with pytest.raises(ValueError):
        next(telemetry.iter_telemetry_batches(replay=[_event()], batch_size=batch_size))


@pytest.mark.parametrize("change", [
    {"process_list": "python"},
    {"cpu": float("nan")},
    {"memory": 101.0},
    {"timestamp": "not-a-date"},
    {"os": {"name": "Linux"}},
])
def test_malformed_replay_rejected(change):
    event = _event()
    event.update(change)
    with pytest.raises(ValueError):
        next(telemetry.iter_telemetry_batches(replay=[event], batch_size=1))


def test_live_collection_samples_each_second_and_refreshes_processes(monkeypatch):
    clock = _Clock()
    calls = []

    def snapshot(host_name=None):
        calls.append((clock.now, host_name))
        event = _event(len(calls) - 1)
        event["process_list"] = [f"process-{len(calls)}"]
        return event

    monkeypatch.setattr(telemetry, "time", clock)
    monkeypatch.setattr(telemetry, "collect_telemetry_snapshot", snapshot)
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(cpu_percent=lambda **kwargs: 0.0))
    batches = telemetry.iter_telemetry_batches(batch_size=3, host_name="override-host")
    assert calls == []
    first = next(batches)
    second = next(batches)
    assert [event["process_list"] for event in first + second] == [
        [f"process-{index}"] for index in range(1, 7)
    ]
    assert len(calls) == 6
    assert all(host == "override-host" for _, host in calls)
    sample_times = [sample_time for sample_time, _ in calls]
    assert all(
        right - left == pytest.approx(1.0)
        for left, right in zip(sample_times, sample_times[1:])
    )
    batches.close()


def test_snapshot_reports_real_process_names_without_placeholder_fallback(monkeypatch):
    processes = [
        SimpleNamespace(info={"name": "python"}),
        SimpleNamespace(info={"name": None}),
        SimpleNamespace(info={"name": "python"}),
        SimpleNamespace(info={"name": "worker"}),
    ]
    fake_psutil = SimpleNamespace(
        cpu_percent=lambda **kwargs: 17.25,
        virtual_memory=lambda: SimpleNamespace(percent=48.5),
        process_iter=lambda *args, **kwargs: iter(processes),
    )
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    event = telemetry.collect_telemetry_snapshot(host_name="test-host")
    assert event["host"] == "test-host"
    assert event["cpu"] == 17.25
    assert event["memory"] == 48.5
    assert set(event["process_list"]) == {"python", "worker"}
    assert len(event["process_list"]) == 2
    processes.clear()
    empty = telemetry.collect_telemetry_snapshot(host_name="test-host")
    assert empty["process_list"] == []


def test_print_batch_is_json_that_can_be_replayed():
    batch = [_event(second) for second in range(60)]
    stream = StringIO()
    telemetry.print_telemetry_batch(batch, stream=stream)
    printed = json.loads(stream.getvalue())
    assert printed == batch
    assert next(telemetry.iter_telemetry_batches(replay=printed)) == batch


def test_cli_print_replay_overrides_server_settings_without_collecting(
    monkeypatch, tmp_path, capsys,
):
    import sant_client

    events = [_event(second) for second in range(120)]
    replay_path = tmp_path / "replay.json"
    replay_path.write_text(json.dumps(events), encoding="utf-8")
    config_path = tmp_path / "client.json"
    config_path.write_text(json.dumps({"server_host": "configured.example"}), encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail("Print replay must not collect telemetry or send HTTP")

    monkeypatch.setattr(sant_client, "send_telemetry_batch", unexpected)
    monkeypatch.setattr(sant_client, "SANTClient", unexpected)
    monkeypatch.setattr(telemetry, "collect_telemetry_snapshot", unexpected)
    assert sant_client.main([
        "--replay", str(replay_path), "--print-batch", "--config", str(config_path),
        "--server-host", "override.example",
    ]) == 0
    printed = capsys.readouterr().out.strip()
    decoder = json.JSONDecoder()
    first, position = decoder.raw_decode(printed)
    remaining = printed[position:].lstrip()
    second, position = decoder.raw_decode(remaining)
    assert first == events[:60]
    assert second == events[60:]
    assert remaining[position:].strip() == ""


def test_cli_sends_every_replay_batch_in_order_without_collection(monkeypatch, tmp_path):
    import sant_client

    events = [_event(second) for second in range(120)]
    replay_path = tmp_path / "replay.json"
    replay_path.write_text(json.dumps(events), encoding="utf-8")
    sent = []

    def send(batch, **destination):
        sent.append((batch, destination))
        return {"status": "ok"}

    def unexpected(*args, **kwargs):
        pytest.fail("Replay must not instantiate monitoring or collect host data")

    monkeypatch.setattr(sant_client, "send_telemetry_batch", send)
    monkeypatch.setattr(sant_client, "SANTClient", unexpected)
    monkeypatch.setattr(telemetry, "collect_telemetry_snapshot", unexpected)
    assert sant_client.main([
        "--replay", str(replay_path), "--server-host", "replay.example",
        "--server-port", "9000", "--quiet",
    ]) == 0
    assert [batch for batch, _ in sent] == [events[:60], events[60:]]
    assert all(destination == {"server_host": "replay.example", "server_port": 9000}
               for _, destination in sent)


@pytest.mark.parametrize("arguments", [["--print-batch"], ["--batch", "--offline"]])
def test_cli_local_live_batch_prints_once_and_closes_generator(monkeypatch, capsys, arguments):
    import sant_client

    batch = [_event(second) for second in range(60)]
    closed = []
    options = []

    def source():
        try:
            yield batch
            pytest.fail("A live batch command should stop after one batch")
        finally:
            closed.append(True)

    def batches(**kwargs):
        options.append(kwargs)
        return source()

    def unexpected(*args, **kwargs):
        pytest.fail("Local batch output must not send HTTP or start monitoring")

    monkeypatch.setattr(sant_client, "iter_telemetry_batches", batches)
    monkeypatch.setattr(sant_client, "send_telemetry_batch", unexpected)
    monkeypatch.setattr(sant_client, "SANTClient", unexpected)
    assert sant_client.main(arguments + ["--server-host", "configured.example"]) == 0
    assert json.loads(capsys.readouterr().out) == batch
    assert options == [{"replay": None, "batch_size": 60}]
    assert closed == [True]


@pytest.mark.parametrize("event_count", [0, 61])
def test_cli_invalid_replay_length_rejected_before_delivery(
    monkeypatch, tmp_path, event_count,
):
    import sant_client

    replay_path = tmp_path / "incomplete.json"
    replay_path.write_text(json.dumps([_event(second) for second in range(event_count)]), encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid replay must be rejected before batching or HTTP")

    monkeypatch.setattr(sant_client, "iter_telemetry_batches", unexpected)
    monkeypatch.setattr(sant_client, "send_telemetry_batch", unexpected)
    monkeypatch.setattr(sant_client, "SANTClient", unexpected)
    with pytest.raises(SystemExit) as failure:
        sant_client.main(["--replay", str(replay_path), "--server-host", "replay.example"])
    assert failure.value.code == 2


def test_legacy_generate_helper_preserves_positive_count_support():
    from sant_client import generate_telemetry_batch

    events = [_event(second) for second in range(10)]
    assert generate_telemetry_batch(count=10, replay=events) == events
