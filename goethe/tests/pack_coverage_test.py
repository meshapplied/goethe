#!/usr/bin/env python3
"""Checks packaging/gen_pack_coverage.py against fixture index.json files."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "packaging" / "gen_pack_coverage.py"


def run_on(entries: list[dict]) -> str:
    """The page gen_pack_coverage.py writes for a fixture index with these pack entries."""
    with tempfile.TemporaryDirectory() as tmp:
        index_path, out_path = Path(tmp) / "index.json", Path(tmp) / "pack-coverage.md"
        index_path.write_text(json.dumps({"serial": 16, "expires": "2027-02-27T00:00:00Z", "entries": entries}))
        args = [sys.executable, str(SCRIPT), str(index_path), str(out_path)]
        out = subprocess.run(args, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        return out_path.read_text()


def main() -> int:
    """Checked and untested packs are counted per arch, and the serial is named."""
    checked, untested = {"arch": "sm_120a", "tier": "base"}, {"arch": "sm_90a", "tier": "untested"}
    page = run_on([checked, untested, checked])
    assert "| `sm_120a` | 2 | 0 |" in page and "| `sm_90a` | 0 | 1 |" in page, page
    assert "serial 16" in page, page
    assert "(none)" in run_on([]), "an index with no entries still produces a page"
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
