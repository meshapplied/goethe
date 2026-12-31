#!/usr/bin/env python3
"""Fails on a pack index expiring within 30 days or a pack_only model listing a GPU no pack runs on."""

import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

WARN = timedelta(days=30)


def cc(arch: str) -> str:
    """sm_120a -> 12.0, sm_80 -> 8.0: the compute capability a pack arch runs on."""
    n = re.fullmatch(r"sm_(\d+)(\d)a?", arch)
    if not n:
        raise ValueError(f"unknown pack arch {arch!r}")
    return f"{n.group(1)}.{n.group(2)}"


def problems(index: dict, registry: list[dict], now: datetime) -> list[str]:
    """Every reason the index or the registry's pack_only models cannot ship."""
    out = []
    expires = datetime.fromisoformat(index["expires"].replace("Z", "+00:00"))
    if expires - now < WARN:
        out.append(f"pack index serial {index['serial']} expires {index['expires']}: re-sign it now")
    covered = {cc(e["arch"]) for e in index["entries"]}
    for m in registry:
        if m.get("pack_only"):
            extra = sorted(set(m.get("supported_sm", [])) - covered)
            if extra:
                out.append(f"{m['id']} is pack_only but lists {extra}, which no pack in the index runs on")
    return out


def main() -> int:
    """Run the checks on the files named on the command line."""
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    reg = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "registry.src.json")
    index, models = json.loads(Path(sys.argv[1]).read_text()), json.loads(reg.read_text())["models"]
    found = problems(index, models, datetime.now(UTC))
    print("\n".join(found) or "ok")
    return 1 if found else 0


def self_test() -> None:
    """Break each rule once and watch it fail."""
    idx = {"serial": 1, "expires": "2027-03-01T00:00:00Z", "entries": [{"arch": "sm_120a"}]}
    reg = [{"id": "m", "pack_only": True, "supported_sm": ["12.0"]}]
    now = datetime(2027, 1, 1, tzinfo=UTC)
    assert problems(idx, reg, now) == []
    assert problems(idx, reg, datetime(2027, 2, 15, tzinfo=UTC)), "expiry inside 30 days must fail"
    assert problems(idx, [{**reg[0], "supported_sm": ["12.0", "8.6"]}], now), "an uncovered GPU must fail"
    assert problems(idx, [{"id": "p", "supported_sm": ["8.6"]}], now) == [], "plain models are not checked"


if __name__ == "__main__":
    self_test()
    raise SystemExit(main())
