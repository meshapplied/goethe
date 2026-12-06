"""Mechanical style linter for the goethe package tree."""

import ast
import hashlib
import io
import re
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent)
SKIP_DIRS = {
    "target", "target-portable", "dist", "build", "__pycache__", ".git", "node_modules", ".work",
    ".cache",
}
SRC = {".py", ".rs", ".cu", ".cuh", ".cpp", ".h", ".sh", ".toml", ".conf", ".sql", ".tmpl", ".service"}
BAD_CHARS = re.compile(
    "[\u2010-\u2015\u2212]|[\U0001F000-\U0001FFFF]|[\u2600-\u27BF]|[\u2B00-\u2BFF]"
)
CTRL = re.compile(
    r"^\s*(if|for|while|switch|else|do|catch|try|namespace|struct|class|enum|union|match|loop|impl|trait|mod|unsafe)\b"
)
SHELL_FN = re.compile(r"^\s*(function\s+)?[A-Za-z_][\w:-]*\s*\(\)\s*\{\s*$|^\s*function\s+[A-Za-z_][\w:-]*\s*\{\s*$")
MAX_COLS = 120
RUFF_VERSION = "0.17.0"
RUFF_ARGS = [
    "check", "--isolated", "--no-cache", "--output-format", "concise", "--line-length", str(MAX_COLS),
    "--target-version", "py311", "--select", "E,F,W,B,UP,I", "--config", "lint.isort.known-first-party = ['lib']",
]
LEAKS = [
    ("internal path", re.compile(r"/scratch/|/data/proj|/home/(?!(?:u|user|you|me)(?![\w-]))[A-Za-z_][\w.-]*")),
    ("AI co-author trailer", re.compile(r"Co-Authored-By:\s*Claude", re.I)),
]
INTERNAL_NAMES = {
    "0d3405be5677f274",
    "1316c85965d4efac",
    "40f50f6ef867b9d9",
    "85eb6d1a1f4969fa",
    "962ac6210ddbcfc8",
    "99e1ea0dc21155f1",
    "e68df4adcb9a946d",
}
WORD = re.compile(r"[a-z0-9]+")
TAILNET = re.compile(r"(?<![\w.])100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.(\d{1,3})\.(\d{1,3})(?![\w]|\.\d)")
LEAK_FIXTURE_SKIP = {"100.100.100.100"}
NO_TEXT = {".dat", ".gz", ".pem", ".png", ".jpg", ".zst", ".bin"}
problems: list[str] = []


def flag(path: Path, line: int, msg: str) -> None:
    """Record a lint problem."""
    problems.append(f"{path.relative_to(ROOT)}:{line}: {msg}")


def lint_python(path: Path, text: str) -> None:
    """Lint a Python source file."""
    for i, line in enumerate(text.splitlines(), 1):
        if len(line) > MAX_COLS:
            flag(path, i, f"line longer than {MAX_COLS} columns ({len(line)})")
    tree = ast.parse(text)
    allowed = set()
    body = tree.body
    if not (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(getattr(body[0], "value", None), ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        flag(path, 1, "missing one-line module docstring")
    else:
        ds = body[0]
        allowed.add(ds.lineno)
        if ds.end_lineno != ds.lineno:
            flag(path, ds.lineno, "module docstring must be one line")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = node.body
            if (
                b
                and isinstance(b[0], ast.Expr)
                and isinstance(getattr(b[0], "value", None), ast.Constant)
                and isinstance(b[0].value.value, str)
            ):
                if b[0].end_lineno != b[0].lineno:
                    flag(path, b[0].lineno, "docstring must be one line")
                allowed.add(b[0].lineno)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(getattr(node, "value", None), ast.Constant)
            and isinstance(node.value.value, str)
            and node.lineno not in allowed
        ):
            flag(path, node.lineno, "stray string statement used as comment")
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            if tok.start[0] == 1 and tok.string.startswith("#!"):
                continue
            flag(path, tok.start[0], f"comment: {tok.string[:50]}")


RUST_CHAR = re.compile(r"'(\\.[^']*|[^\\'])'")


def strip_strings(line: str, rust: bool = False) -> str:
    """Remove string literals for comment scanning; in Rust a quote only opens a char literal, never a lifetime."""
    out, i, q = [], 0, None
    while i < len(line):
        c = line[i]
        if q:
            if c == "\\":
                i += 2
                continue
            if c == q:
                q = None
            i += 1
            continue
        if rust and c == "'":
            m = RUST_CHAR.match(line, i)
            if m:
                i = m.end()
            else:
                out.append(c)
                i += 1
            continue
        if c in "\"'":
            q = c
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def lint_clike(path: Path, lines: list[str], marker: str) -> None:
    """Lint C-like or shell sources."""
    n = len(lines)
    header_ok = False
    start = 0
    if lines and lines[0].startswith("#!"):
        start = 1
    if start < n and lines[start].strip().startswith(marker):
        header_ok = True
        if start + 1 < n and lines[start + 1].strip().startswith(marker):
            flag(path, start + 2, "header must be one line")
    if not header_ok:
        flag(path, start + 1, "missing one-line header comment")
    fn_open = None
    pending_sig = None
    for i, raw in enumerate(lines):
        s = raw.strip()
        code = strip_strings(raw, rust=path.suffix == ".rs")
        is_comment_line = (i == 0 and s.startswith("#!")) is False and (
            s.startswith(marker) or s.startswith("/*") or (marker == "//" and s.startswith("*"))
        )
        if marker == "//" and "/*" in code:
            flag(path, i + 1, "block comment")
        if is_comment_line:
            if i == start and header_ok:
                continue
            if fn_open is not None and i == fn_open + 1:
                continue
            flag(path, i + 1, f"comment: {s[:50]}")
            continue
        idx = code.find(marker)
        if idx > 0 and marker == "//" and not code[:idx].rstrip().endswith(":") and "http" not in code[:idx + 8]:
            flag(path, i + 1, f"inline comment: {raw.strip()[-50:]}")
        if marker == "#" and re.search(r"\s#\s", code):
            flag(path, i + 1, f"inline comment: {raw.strip()[-50:]}")
        text = code.strip()
        if not text:
            continue
        if marker == "#" and SHELL_FN.match(code):
            fn_open = i
            continue
        if marker == "//":
            if (
                pending_sig is None
                and "(" in text
                and not CTRL.match(text)
                and not text.startswith(("return", "}", ")", ".", "="))
                and "=" not in text.split("(")[0]
            ):
                pending_sig = i
            if pending_sig is not None and text.endswith(";"):
                pending_sig = None
            if text.endswith("{") and pending_sig is not None:
                fn_open = i
                pending_sig = None
            elif text.endswith("{"):
                fn_open = None
            if text in ("}", "};"):
                pending_sig = None


def lint_shell_like(path: Path, lines: list[str]) -> None:
    """Lint shell scripts."""
    lint_clike(path, lines, "#")


def ruff_command() -> list[str] | None:
    """Ruff on PATH, else a pinned ruff in a throwaway uv tool environment (never the dev py-env)."""
    if shutil.which("ruff"):
        return ["ruff"]
    if shutil.which("uvx"):
        return ["uvx", f"ruff@{RUFF_VERSION}"]
    return None


def lint_ruff(files: list[Path]) -> None:
    """Run ruff with the repo rule set over the Python files and record its findings."""
    if not files:
        return
    cmd = ruff_command()
    if cmd is None:
        problems.append("ruff unavailable: install ruff or uv")
        return
    proc = subprocess.run([*cmd, *RUFF_ARGS, *map(str, files)], capture_output=True, text=True, cwd=ROOT)
    found = [ln for ln in proc.stdout.splitlines() if re.match(r"^\S+:\d+:\d+: ", ln)]
    problems.extend(f"ruff {ln}" for ln in found)
    if proc.returncode != 0 and not found:
        problems.append(f"ruff failed: {(proc.stderr or proc.stdout).strip()[-300:]}")


def leaks(text: str, names: set[str] = INTERNAL_NAMES) -> list[str]:
    """Local paths, tailnet addresses, AI co-author lines, and internal names (stored as sha256 prefixes)."""
    found = [name for name, rx in LEAKS if rx.search(text)]
    if any(hashlib.sha256(w.encode()).hexdigest()[:16] in names for w in WORD.findall(text.lower())):
        found.append("internal name")
    for m in TAILNET.finditer(text):
        addr = m.group(0)
        cidr = text[m.end() : m.end() + 3] == "/10" and (m.group(2), m.group(3)) == ("0", "0")
        if not (addr.startswith("100.64.1.") or addr in LEAK_FIXTURE_SKIP or cidr):
            found.append("tailnet address")
            break
    return found


def leaks_selftest() -> None:
    """The guard flags each kind of leak and passes the placeholders the tests use."""
    bad = ["cd /scratch/x", "/home/alice/bin", "/data/proj/a", "host 100.90.1.2", "100.64.2.1",
           "Co-Authored-By: Claude <x>"]
    good = ["/home/u/bin", "/home/user/x", "100.64.1.7", "100.64.0.0/10", "100.100.100.100", "1100.64.9.9", "10.0.0.1",
            "100.128.0.1"]
    for text in bad:
        if not leaks(text):
            problems.append(f"leak guard self-test: not flagged: {text}")
    for text in good:
        if leaks(text):
            problems.append(f"leak guard self-test: wrongly flagged: {text}")
    probe = {hashlib.sha256(b"examplebox").hexdigest()[:16]}
    if leaks("ssh ExampleBox now", probe) != ["internal name"] or leaks("an example box", probe):
        problems.append("leak guard self-test: internal names are not matched by word")


def lint_leaks() -> None:
    """Scan every tracked text file of the repository for internal details."""
    top = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode != 0:
        return
    repo = Path(top.stdout.strip())
    listed = subprocess.run(["git", "-C", str(repo), "ls-files", "-z"], capture_output=True, text=True).stdout
    names = [n for n in listed.split("\0") if n]
    for name in names:
        path = repo / name
        if path.suffix in NO_TEXT or path.resolve() == Path(__file__).resolve() or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        for i, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            for kind in leaks(line):
                problems.append(f"{name}:{i}: {kind}")


SERVE_PATH_FILES = {
    "crates/core/src/supervisor.rs",
    "crates/core/src/supervisor_load.rs",
    "crates/core/src/supervisor_lifecycle.rs",
    "crates/goethed/src/mux.rs",
    "crates/core/src/nginx.rs",
}
CODE_LABEL = re.compile(r'=\s*"([A-Z]+(?:_[A-Z0-9]+)+)"')


def error_codes() -> set[str]:
    """Every stable error code label declared in errcode.rs."""
    text = (ROOT / "crates" / "core" / "src" / "errcode.rs").read_text(encoding="utf-8")
    return set(CODE_LABEL.findall(text))


def lint_serve_path_errors(path: Path, text: str, codes: set[str]) -> None:
    """On the serve path (engine supervisor, gateway mux, gateway), a literal Err(...) must name a known error code."""
    rel = path.relative_to(ROOT).as_posix()
    if rel not in SERVE_PATH_FILES:
        return
    for m in re.finditer(r"\bErr\(", text):
        depth, i = 0, m.end() - 1
        while i < len(text):
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = text[m.start() : i + 1]
        if not re.match(r'Err\(\s*(&?format!|")', body):
            continue
        if not any(re.search(rf"\b{code}\b", body) for code in codes):
            line = text.count("\n", 0, m.start()) + 1
            flag(path, line, "serve-path Err carries no error code from errcode.rs Code")


def lint_test_key() -> None:
    """The test-release-key feature never reaches a shipped binary: not a default, not in a release script or job."""
    name = "test-release-key"
    for toml in sorted(ROOT.rglob("Cargo.toml")):
        if any(p in SKIP_DIRS for p in toml.relative_to(ROOT).parts):
            continue
        for m in re.finditer(r"^default\s*=\s*\[([^\]]*)\]", toml.read_text(encoding="utf-8"), re.M):
            if name in m.group(1):
                problems.append(f"{toml.relative_to(ROOT)}: {name} is a default feature")
    workflows = ROOT.parent / ".github" / "workflows"
    shipped = [*sorted((ROOT / "packaging").glob("*")), ROOT / "cdn" / "install.sh", workflows / "release.yml"]
    for path in shipped:
        if path.is_file() and name in path.read_text(encoding="utf-8", errors="replace"):
            problems.append(f"{path.relative_to(ROOT.parent)}: passes {name}")
    ci = workflows / "ci.yml"
    if ci.is_file() and name in ci.read_text(encoding="utf-8").partition("\n  package-smoke:")[2]:
        problems.append(f".github/workflows/ci.yml: the package-smoke job passes {name}")


def main() -> int:
    """Walk the package tree and print style violations."""
    leaks_selftest()
    lint_leaks()
    lint_test_key()
    codes = error_codes()
    py_files: list[Path] = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if not path.is_file() or any(p in SKIP_DIRS for p in rel.parts):
            continue
        if path.suffix not in SRC and path.name not in {"Dockerfile"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            if BAD_CHARS.search(line):
                flag(path, i, "emoji or dash character")
        lines = text.splitlines()
        if path.suffix == ".py":
            py_files.append(path)
            lint_python(path, text)
        elif path.suffix in {".rs", ".cu", ".cuh", ".cpp", ".h"}:
            lint_clike(path, lines, "//")
            if path.suffix == ".rs":
                lint_serve_path_errors(path, text, codes)
        elif path.suffix in {".sh", ".toml", ".conf", ".service", ".tmpl"} or path.name == "Dockerfile":
            lint_shell_like(path, lines)
        elif path.suffix == ".sql":
            lint_clike(path, lines, "--")
    for other in sorted(ROOT.rglob("*")):
        if other.is_file() and other.suffix in {".md", ".patch", ".json", ".lock", ".txt"} and not any(
            p in SKIP_DIRS for p in other.relative_to(ROOT).parts
        ):
            for i, line in enumerate(other.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if other.suffix == ".patch" and not (line.startswith("+") and not line.startswith("+++")):
                    continue
                if BAD_CHARS.search(line):
                    flag(other, i, "emoji or dash character")
    lint_ruff(py_files)
    print("\n".join(problems) if problems else "lint clean")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
