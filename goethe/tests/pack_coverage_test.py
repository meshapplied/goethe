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
        index_path.write_text(json.dumps({"entries": entries}))
        args = [sys.executable, str(SCRIPT), str(index_path), str(out_path)]
        out = subprocess.run(args, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        return out_path.read_text()


def main() -> int:
    page = run_on([{"arch": "sm_120a"}, {"arch": "sm_90a"}, {"arch": "sm_120a"}])
    assert "`sm_120a`" in page and "`sm_90a`" in page, "every distinct arch in the index is listed"
    assert page.count("sm_120a") == 1, "a repeated arch is listed once"
    empty_page = run_on([])
    assert "(none)" in empty_page, "an index with no entries still produces a page"
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
