"""Checks the writing rules of this repository (see STYLE.md).

Rules:
  R1  em dash (U+2014) anywhere
  R2  en dash (U+2013) set between spaces
  R3  emoji
  R4  a phrase from tools/style_banned.txt
  R5  first person singular in Markdown prose

A line that contains the marker "style: ignore" is skipped.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Literal, NamedTuple

ROOT = Path(__file__).resolve().parent.parent
BANNED_FILE = Path(__file__).resolve().parent / "style_banned.txt"
CHECKED_SUFFIXES = {".md", ".py", ".ts", ".toml", ".yml"}
IGNORE_MARKER = "style: ignore"

_EM_DASH = "\u2014"
_SPACED_EN_DASH = re.compile("\\s\u2013\\s")
_EMOJI = re.compile("[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]")
_FIRST_PERSON = re.compile(
    "(?<![\\w'\u2019/])(?:I(?:['\u2019](?:m|ve|d|ll))?|[Mm]y(?:self)?|[Mm]e)(?![\\w'\u2019/])"
)
_INLINE_CODE = re.compile(r"`[^`]*`")
_FENCE = re.compile(r"^\s*(```|~~~)")


class Violation(NamedTuple):
    line: int
    rule: str
    excerpt: str


def load_banned(path: Path = BANNED_FILE) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip().lower() for ln in lines if ln.strip() and not ln.startswith("#")]


def find_violations(
    text: str, kind: Literal["markdown", "code"], banned: list[str] | None = None
) -> list[Violation]:
    """Returns every rule violation in ``text``, in line order."""
    if banned is None:
        banned = load_banned()
    banned_patterns = [re.compile(r"(?<!\w)" + re.escape(p), re.IGNORECASE) for p in banned]
    found: list[Violation] = []
    fence = None  # the marker that opened the code block the line is in
    for number, line in enumerate(text.splitlines(), start=1):
        opener = _FENCE.match(line) if kind == "markdown" else None
        if opener and fence in (None, opener.group(1)):
            fence = None if fence else opener.group(1)
            continue
        in_fence = fence is not None
        if IGNORE_MARKER in line:
            continue
        excerpt = line.strip()[:80]
        if _EM_DASH in line:
            found.append(Violation(number, "R1", excerpt))
        if _SPACED_EN_DASH.search(line):
            found.append(Violation(number, "R2", excerpt))
        if _EMOJI.search(line):
            found.append(Violation(number, "R3", excerpt))
        if any(p.search(line) for p in banned_patterns):
            found.append(Violation(number, "R4", excerpt))
        if kind == "markdown" and not in_fence:
            if _FIRST_PERSON.search(_INLINE_CODE.sub("", line)):
                found.append(Violation(number, "R5", excerpt))
    return found


def checked_files(root: Path = ROOT) -> list[Path]:
    """Tracked files plus new files that are not ignored, limited to the checked types."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root, check=True, capture_output=True,
    ).stdout.decode("utf-8")
    paths = [root / name for name in out.split("\0") if name]
    return [p for p in paths if p.suffix in CHECKED_SUFFIXES and p.is_file()]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if hasattr(sys.stdout, "reconfigure"):  # an excerpt may hold what the console cannot show
        sys.stdout.reconfigure(errors="backslashreplace")
    files = [Path(a) for a in args] if args else checked_files()
    banned = load_banned()
    count = 0
    for path in files:
        kind = "markdown" if path.suffix == ".md" else "code"
        for v in find_violations(path.read_text(encoding="utf-8"), kind, banned):
            print(f"{path}:{v.line}: {v.rule} {v.excerpt}")
            count += 1
    if count:
        print(f"{count} style violation(s) in {len(files)} file(s) checked.")
        return 1
    print(f"Style check passed, {len(files)} file(s) checked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
