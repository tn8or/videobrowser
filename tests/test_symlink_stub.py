import hashlib
from pathlib import Path

import pytest

from videobrowser.probe import ProbeError, probe, symlink_stub_target


def _xsym(path: Path, target: str) -> Path:
    body = f"XSym\n{len(target):04d}\n{hashlib.md5(target.encode()).hexdigest()}\n{target}\n"
    path.write_bytes(body.encode().ljust(1067, b" "))
    return path


def test_a_mac_symlink_on_a_share_is_named_as_such(tmp_path: Path):
    target = "/Users/x/Movies/trackdays.fcpbundle/__AsyncCopying/GX021427-iulL9j.mov"
    stub = _xsym(tmp_path / "GX021427.mov", target)
    assert symlink_stub_target(stub) == target
    with pytest.raises(ProbeError, match="macOS symlink to /Users/x/Movies"):
        probe(stub)
    other = tmp_path / "short.mov"
    other.write_bytes(b"x" * 1067)
    assert symlink_stub_target(other) is None
    assert symlink_stub_target(tmp_path / "missing.mov") is None
