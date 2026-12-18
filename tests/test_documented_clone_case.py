# -*- coding: utf-8 -*-
"""Pin the documented clone URL to the canonical repository path.

GitHub repository names are case-insensitive for HTTP routing, but the local
directory git creates is taken verbatim from the URL path. A doc that clones
``QBoson/Kaiwu-pytorch-plugin`` and then tells the reader to ``cd`` into the
lowercase directory fails on case-sensitive filesystems (Linux), which is the
primary platform for this project. Keep every documented clone URL canonical
and the following ``cd`` consistent with the directory git actually creates.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = "qboson/kaiwu-pytorch-plugin"
CLONE_RE = re.compile(r"git clone\s+https://github\.com/([^\s]+?)(?:\.git)?/?\s*$")
CD_RE = re.compile(r"cd\s+(\S+)")


def _markdown_files():
    return [p for p in ROOT.rglob("*.md") if ".git" not in p.parts]


def test_documented_clone_urls_are_canonical():
    """Every documented github clone URL uses the canonical lowercase path."""
    offenders = []
    for path in _markdown_files():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = CLONE_RE.search(line.strip())
            if not match:
                continue
            owner_repo = match.group(1)
            # Compare literally, not case-insensitively: git creates the local
            # directory from the URL path verbatim, so a non-canonical casing
            # both produces a different directory name and breaks the cd.
            if owner_repo != CANONICAL:
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {owner_repo}")
    assert not offenders, "non-canonical clone URLs:\n" + "\n".join(offenders)


def test_clone_cd_directories_are_consistent():
    """The cd after a documented clone matches the directory git creates."""
    problems = []
    for path in _markdown_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines):
            match = CLONE_RE.search(line.strip())
            if not match:
                continue
            if lineno + 1 >= len(lines):
                continue
            cd = CD_RE.match(lines[lineno + 1].strip())
            if not cd:
                continue  # not every clone is followed by a cd
            created_dir = match.group(1).split("/")[-1]
            cd_root = cd.group(1).split("/")[0]
            if cd_root != created_dir:
                problems.append(
                    f"{path.relative_to(ROOT)}:{lineno}: clone creates "
                    f"'{created_dir}' but next line cds into '{cd.group(1)}'"
                )
    assert not problems, "clone/cd mismatch:\n" + "\n".join(problems)
