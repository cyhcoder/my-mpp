"""Offline checks for the pond memory store and its on-disk contract."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from maapetit.agent.inland_store import PondStore
from maapetit.agent.task_control import TaskStopped


def valid(data: dict[str, object]) -> bool:
    return isinstance(data.get("id"), int)


def test_first_save_and_reload_independent_files(tmp_path: Path) -> None:
    root = tmp_path / "pond_memory"
    logs = []
    store = PondStore(root, logs.append)
    assert store.load("routes", valid) is None
    assert store.save("routes", {"id": 1}, valid)
    assert store.save("device_profile", {"id": 2}, valid)
    assert json.loads((root / "routes.json").read_bytes()) == {"id": 1}
    assert json.loads((root / "device_profile.json").read_bytes()) == {"id": 2}
    assert PondStore(root, logs.append).load("routes", valid) == {"id": 1}
    assert not logs


def test_unknown_names_cannot_access_other_files(tmp_path: Path) -> None:
    root = tmp_path / "pond_memory"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_bytes(b'{"id":1}')
    logs = []
    store = PondStore(root, logs.append)
    assert store.load("../outside", valid) is None
    assert not store.save("../outside", {"id": 2}, valid)
    assert outside.read_bytes() == b'{"id":1}'
    assert logs


def test_size_limit_is_in_utf8_bytes_on_read_and_write(tmp_path: Path) -> None:
    logs = []
    store = PondStore(tmp_path, logs.append)
    path = tmp_path / "routes.json"
    # Compact JSON with a 65536-byte payload, including braces and keys.
    full = {"id": 1, "text": "a" * (65536 - 18)}
    assert store.save("routes", full, valid)
    assert path.stat().st_size == 65536
    assert store.load("routes", valid) == full
    assert not store.save("routes", {"id": 2, "text": "鱼" * 22000}, valid)
    assert logs and store.load("routes", valid) == full
    logs.clear()
    path.write_bytes(path.read_bytes() + b" ")
    assert store.load("routes", valid) is None
    assert logs


@pytest.mark.parametrize("broken", [
    b"{", b"[]", b'{"id":"wrong"}', b'\xff', b"[" * 1500 + b"]" * 1500,
    b'{"id":1,"id":2}', b'{"id":1,"a":NaN}', b'{"id":1,"a":1e999}',
    br'{"id":1,"a":"\ud800"}',
], ids=["partial", "array", "schema", "utf8", "depth", "duplicate", "nan", "overflow", "surrogate"])
def test_invalid_primary_falls_back_and_cannot_replace_good_backup(tmp_path: Path, broken: bytes) -> None:
    logs = []
    store = PondStore(tmp_path, logs.append)
    assert store.save("routes", {"id": 1}, valid)
    assert store.save("routes", {"id": 2}, valid)
    (tmp_path / "routes.json").write_bytes(broken)
    assert store.load("routes", valid) == {"id": 1}
    assert logs
    assert store.save("routes", {"id": 3}, valid)
    assert json.loads((tmp_path / "routes.backup.json").read_bytes()) == {"id": 1}
    assert store.load("routes", valid) == {"id": 3}


@pytest.mark.parametrize("bad", [
    {"id": "wrong"}, {"id": 1, "data": object()}, {"id": 1, "data": float("nan")},
    {"id": 1, 2: "a", "2": "b"}, {"id": 1, "data": "\ud800"},
])
def test_invalid_save_never_advances_primary_or_backup(tmp_path: Path, bad: dict) -> None:
    logs = []
    store = PondStore(tmp_path, logs.append)
    assert store.save("routes", {"id": 1}, valid)
    assert store.save("routes", {"id": 2}, valid)
    assert not store.save("routes", bad, valid)
    assert logs
    assert store.load("routes", valid) == {"id": 2}
    assert json.loads((tmp_path / "routes.backup.json").read_bytes()) == {"id": 1}


def test_io_errors_are_logged_without_disclosing_data_or_paths(tmp_path: Path) -> None:
    logs = []
    (tmp_path / "routes.json").mkdir()
    (tmp_path / "routes.backup.json").write_bytes(b'{"id":1}')
    store = PondStore(tmp_path, logs.append)
    assert store.load("routes", valid) == {"id": 1}
    assert logs
    logs.clear()
    assert not store.save("routes", {"id": 3, "data": "private"}, valid)
    assert logs and all(str(tmp_path) not in log and "private" not in log for log in logs)
    assert (tmp_path / "routes.json").is_dir()


@pytest.mark.parametrize("target", ["routes.json", "routes.backup.json"])
def test_failed_publish_leaves_readable_files_and_no_temps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str,
) -> None:
    logs = []
    store = PondStore(tmp_path, logs.append)
    assert store.save("routes", {"id": 1}, valid)
    assert store.save("routes", {"id": 2}, valid)
    before = set(tmp_path.iterdir())
    replace = os.replace

    def fail_publish(src, dst):
        if Path(dst).name == target:
            raise PermissionError
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_publish)
    assert not store.save("routes", {"id": 3}, valid)
    assert logs
    assert store.load("routes", valid) == {"id": 2}
    assert json.loads((tmp_path / "routes.backup.json").read_bytes())["id"] in (1, 2)
    assert set(tmp_path.iterdir()) == before


def test_validator_errors_degrade_but_task_stops_propagate(tmp_path: Path) -> None:
    logs = []
    store = PondStore(tmp_path, logs.append)
    assert store.save("routes", {"id": 1}, valid)

    def stopped(_):
        raise TaskStopped

    with pytest.raises(TaskStopped):
        store.load("routes", stopped)
    with pytest.raises(TaskStopped):
        store.save("routes", {"id": 2}, stopped)

    def invalid(data):
        return bool(data.get("nested").get("ready"))

    def unavailable(_):
        raise OSError

    for check in (invalid, unavailable):
        assert store.load("routes", check) is None
        assert not store.save("routes", {"id": 2}, check)
    assert logs and store.load("routes", valid) == {"id": 1}


def test_concurrent_updates_require_reload_before_retry(tmp_path: Path) -> None:
    logs = []
    first, second = PondStore(tmp_path, logs.append), PondStore(tmp_path, logs.append)
    assert first.load("routes", valid) is second.load("routes", valid) is None
    assert first.save("routes", {"id": 1}, valid)
    assert not second.save("routes", {"id": 2}, valid)
    assert not PondStore(tmp_path, logs.append).save("routes", {"id": 2}, valid)
    assert second.load("routes", valid) == {"id": 1}
    assert second.save("routes", {"id": 3}, valid)
    assert not first.save("routes", {"id": 4}, valid)
    assert not first.save("routes", {"id": 4}, valid)
    assert first.save("device_profile", {"id": 5}, valid)
    assert first.load("routes", valid) == {"id": 3}
    assert first.save("routes", {"id": 6}, valid)
    assert logs


def test_recovery_also_checks_the_backup_snapshot(tmp_path: Path) -> None:
    backup = tmp_path / "routes.backup.json"
    backup.write_bytes(b'{"id":1}')
    logs = []
    store = PondStore(tmp_path, logs.append)
    assert not store.save("routes", {"id": 2}, valid)
    assert store.load("routes", valid) == {"id": 1}
    backup.write_bytes(b'{"id":3}')
    assert not store.save("routes", {"id": 4}, valid)
    assert store.load("routes", valid) == {"id": 3}
    assert store.save("routes", {"id": 5}, valid)
    assert json.loads(backup.read_bytes()) == {"id": 3}


def test_other_process_cannot_publish_between_check_and_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = PondStore(tmp_path, print)
    assert store.save("routes", {"id": 1}, valid)
    replace = os.replace
    competing_writer = """
import sys
from pathlib import Path
from maapetit.agent.inland_store import PondStore
logs = []
store = PondStore(Path(sys.argv[1]), logs.append)
assert store.load('routes', bool) == {'id': 1}
assert not store.save('routes', {'id': 3}, bool)
assert logs
"""

    def interleave(src, dst):
        if Path(dst).name == "routes.json":
            subprocess.run([sys.executable, "-B", "-c", competing_writer, str(tmp_path)],
                           check=True, timeout=8)
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interleave)
        assert store.save("routes", {"id": 2}, valid)
    assert store.load("routes", valid) == {"id": 2}
    assert store.save("routes", {"id": 4}, valid)


@pytest.mark.parametrize("target", ["routes.json", "routes.lock"])
def test_does_not_follow_symlinks(tmp_path: Path, target: str) -> None:
    root = tmp_path / "pond_memory"
    root.mkdir()
    outside = tmp_path / "outside.json"
    if target == "routes.json":
        outside.write_bytes(b'{"id":1}')
    try:
        (root / target).symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation not permitted")
    logs = []
    store = PondStore(root, logs.append)
    assert store.load("routes", valid) is None
    assert not store.save("routes", {"id": 2}, valid)
    assert not (root / "routes.backup.json").exists()
    assert outside.exists() == (target == "routes.json")
    assert logs
