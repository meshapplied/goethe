"""Wheel URLs are mapped to public release versions for the advisory database."""

import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

for line in Path(sys.argv[1]).read_text().splitlines():
    line = line.strip()
    if not line or line.startswith(("#", "--hash=")):
        continue
    req = line.rstrip(" \\")
    if " @ " in req:
        name, url = req.split(" @ ")
        wheel = unquote(Path(urlsplit(url).path).name)
        dist, version, _ = wheel.split("-", 2)
        if dist != name or not wheel.endswith(".whl"):
            raise ValueError(f"unrecognized wheel for {name}")
        req = f"{name}=={version.split('+')[0]}"
    print(req)
