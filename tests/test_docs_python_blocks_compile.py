"""Compile-guard for Python snippets embedded in documentation sources.

Guards against two classes of upstream regressions:

- Indented code blocks that break compilation when copied verbatim
  (upstream issue #1787: FAQ quick-start snippet).
- Non-breaking spaces (U+00A0) used as indentation inside Python code
  blocks, which break copy-paste execution (upstream issue #340: CIM
  sampler snippet in introduction.md).

Every ``python`` / ``{code-block} python`` fenced block under
``docs/source`` must ``compile()`` cleanly and must not contain U+00A0.
A block can opt out with a ``# docs-compile-skip`` comment (e.g. for
illustrative pseudo-code that is not meant to run).
"""

import re
import unittest
from pathlib import Path

DOCS_SOURCE = Path(__file__).resolve().parents[1] / "docs" / "source"

FENCE_RE = re.compile(r"^```(?:\{code-block\}\s+python|python)\s*$")
NBSP = "\u00a0"
SKIP_MARKER = "# docs-compile-skip"


def iter_python_blocks():
    """Yield (path, lineno, source) for every python fenced block."""
    for md in sorted(DOCS_SOURCE.rglob("*.md")):
        lines = md.read_text(encoding="utf-8").splitlines()
        i = 0
        while i < len(lines):
            if FENCE_RE.match(lines[i]):
                start = i + 1  # 1-based line number of the first code line
                buf = []
                j = i + 1
                while j < len(lines) and not lines[j].startswith("```"):
                    buf.append(lines[j])
                    j += 1
                yield md, start, "\n".join(buf)
                i = j
            i += 1


class TestDocsPythonBlocksCompile(unittest.TestCase):
    def test_blocks_are_wellformed(self):
        """All python snippets compile and contain no non-breaking spaces."""
        problems = []
        checked = 0
        for md, lineno, src in iter_python_blocks():
            rel = md.relative_to(DOCS_SOURCE.parent.parent)
            if SKIP_MARKER in src:
                continue
            checked += 1
            if NBSP in src:
                problems.append(f"{rel}:{lineno}: non-breaking space (U+00A0) in python block")
            try:
                compile(src, str(rel), "exec")
            except SyntaxError as exc:
                problems.append(
                    f"{rel}:{lineno}: SyntaxError {exc.msg} (line {exc.lineno})"
                )
        self.assertTrue(checked > 0, "no python blocks found under docs/source")
        self.assertEqual(problems, [], "\n".join(problems))

    def test_faq_quickstart_snippet(self):
        """Regression anchor for upstream issue #1787 (FAQ indentation)."""
        snippet = None
        for md, _lineno, src in iter_python_blocks():
            if md.name == "faq.md" and "SimulatedAnnealingOptimizer" in src:
                snippet = src
        self.assertIsNotNone(snippet, "FAQ SA snippet not found")
        self.assertNotIn(NBSP, snippet)
        compile(snippet, "faq.md", "exec")

    def test_introduction_cim_snippet(self):
        """Regression anchor for upstream issue #340 (NBSP indentation)."""
        snippet = None
        for md, _lineno, src in iter_python_blocks():
            if md.name == "introduction.md" and "CIMOptimizer" in src:
                snippet = src
        self.assertIsNotNone(snippet, "introduction CIM snippet not found")
        self.assertNotIn(NBSP, snippet)
        compile(snippet, "introduction.md", "exec")

    def test_every_cimoptimizer_block_sets_save_dir_first(self):
        """SDK precondition guard for upstream issue #451.

        The Kaiwu SDK raises ``ValueError: The save directory is required``
        from ``CIMOptimizer.__init__`` while
        ``kaiwu.common.CheckpointManager.save_dir`` is unset, before any
        credential handling (verified on kaiwu 1.3.1 and 1.4.3). Every
        python block under ``docs/source`` that constructs a
        ``CIMOptimizer`` must assign ``CheckpointManager.save_dir`` first;
        the discovery assertion keeps the scan from passing vacuously.
        """
        construct_re = re.compile(r"CIMOptimizer\s*\(")
        save_dir_re = re.compile(r"CheckpointManager\.save_dir\s*=")
        found = 0
        offenders = []
        for md, lineno, src in iter_python_blocks():
            if not construct_re.search(src):
                continue
            found += 1
            lines = src.splitlines()
            for idx, line in enumerate(lines):
                if construct_re.search(line):
                    if not save_dir_re.search("\n".join(lines[:idx])):
                        offenders.append(f"{md.name} (first code line {lineno})")
                    break
        self.assertGreaterEqual(
            found, 3,
            "discovery: expected the quickstart and the three fixed CIM "
            "blocks under docs/source; the scan found none of them",
        )
        self.assertEqual(
            offenders, [],
            "blocks constructing CIMOptimizer without setting "
            "CheckpointManager.save_dir first: " + ", ".join(offenders),
        )


if __name__ == "__main__":
    unittest.main()
