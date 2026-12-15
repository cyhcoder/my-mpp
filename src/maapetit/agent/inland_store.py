"""Local, bounded JSON snapshots for pond fishing."""
from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
import json
import os
from pathlib import Path
import stat
import tempfile
from typing import cast

from maapetit.agent.navigation.models import NavigationError

_LIMIT = 64 * 1024
_NAMES = ("routes", "device_profile", "inference_profile")
_Data = dict[str, object]
_Validator = Callable[[_Data], bool]


def _encode(data: _Data) -> bytes:
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _unique(pairs: list[tuple[str, object]]) -> _Data:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError
    return data


def _check_file(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISREG(mode):  # Avoid following links or waiting on a FIFO.
        raise OSError


def _read(path: Path) -> bytes | None:
    _check_file(path)
    try:
        with path.open("rb") as stream:
            return stream.read(_LIMIT + 1)
    except FileNotFoundError:
        return None


@contextmanager
def _writer(path: Path) -> Generator[None, None, None]:
    # Lock a stable sidecar, never the replaced inode. Closing releases the lock.
    sidecar = path.with_suffix(".lock")
    _check_file(sidecar)
    with sidecar.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _publish(path: Path, raw: bytes) -> None:
    temp = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    try:
        with temp:
            temp.write(raw)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


class PondStore:
    """One instance per independent read/modify/write context; reload on conflict."""

    def __init__(self, root: Path, log: Callable[[str], None]) -> None:
        self._root = root
        self._log = log
        self._seen: dict[Path, bytes | None] = {}

    def _decode(self, path: Path, raw: bytes | None, valid: _Validator) -> _Data | None:
        if raw is None:
            return None
        try:
            if len(raw) > _LIMIT:
                raise ValueError
            parsed = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
            if isinstance(parsed, dict):
                data = cast(_Data, parsed)
                _encode(data)  # Reject non-finite numbers and unpaired Unicode surrogates.
                if valid(data):
                    return data
        except NavigationError:  # TaskStopped is also a ValueError.
            raise
        except (ValueError, TypeError, RecursionError, OverflowError, LookupError, AttributeError):
            pass
        self._log(f"鱼塘记忆：{path.name} 超限或校验失败。")
        return None

    def load(self, name: str, valid: _Validator) -> _Data | None:
        if name not in _NAMES:
            self._log("鱼塘记忆：忽略未知文件名。")
            return None
        for suffix in (".json", ".backup.json"):
            path = self._root / (name + suffix)
            self._seen.pop(path, None)
            try:
                raw = _read(path)
                data = self._decode(path, raw, valid)
                self._seen[path] = raw
            except OSError as error:
                self._log(f"鱼塘记忆：{path.name} 读取失败 ({type(error).__name__})。")
                continue
            if data is not None:
                return data
        return None

    def save(self, name: str, data: _Data, valid: _Validator) -> bool:
        if name not in _NAMES:
            self._log("鱼塘记忆：忽略未知文件名。")
            return False
        path = self._root / f"{name}.json"
        try:
            raw = _encode(data)
            if self._decode(path, raw, valid) is None:
                return False
            self._root.mkdir(parents=True, exist_ok=True)
            with _writer(path):
                previous = _read(path)
                backup = self._root / f"{name}.backup.json"
                good = self._decode(path, previous, valid) is not None
                if previous != self._seen.get(path) or (not good and _read(backup) != self._seen.get(backup)):
                    self._log(f"鱼塘记忆：{name} 已更新，跳过旧快照。")
                    return False
                if good and previous is not None:
                    _publish(backup, previous)
                _publish(path, raw)
                self._seen[path] = raw
                return True
        except NavigationError:
            raise
        except (OSError, TypeError, ValueError, RecursionError, OverflowError) as error:
            self._log(f"鱼塘记忆：{name} 保存失败 ({type(error).__name__})。")
            return False
