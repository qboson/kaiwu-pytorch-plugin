"""Compile-guard for Python snippets embedded in documentation sources.

Guards against two classes of upstream regressions:

- Indented code blocks that break compilation when copied verbatim
  (upstream issue #1787: FAQ quick-start snippet).
- Non-breaking spaces (U+00A0) used as indentation inside Python code
  blocks, which break copy-paste execution (upstream issue #340: CIM
  sampler snippet in introduction.md).

Every ``python`` or ``py`` fence (including MyST ``{code-block}``) under
``docs/source`` must ``compile()`` cleanly and must not contain U+00A0.
A block can opt out with a ``# docs-compile-skip`` comment (e.g. for
illustrative pseudo-code that is not meant to run).
"""

import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

DOCS_SOURCE = Path(__file__).resolve().parents[1] / "docs" / "source"

FENCE_RE = re.compile(r"^```(?:\{code-block\}\s+)?py(?:thon)?\s*$")
NBSP = "\u00a0"
SKIP_MARKER = "# docs-compile-skip"


def iter_python_blocks(root=DOCS_SOURCE):
    """Yield the path, first code line (1-based) and source of each Python fence."""
    for md in sorted(root.rglob("*.md")):
        lines = md.read_text(encoding="utf-8").splitlines()
        i = 0
        while i < len(lines):
            if FENCE_RE.match(lines[i]):
                start = i + 2  # i indexes the opening fence, not the code.
                buf = []
                j = i + 1
                while j < len(lines) and not lines[j].startswith("```"):
                    buf.append(lines[j])
                    j += 1
                yield md, start, "\n".join(buf)
                i = j
            i += 1


def block_problems(rel, lineno, src):
    """Report locations in the Markdown file so CI points to the offending line."""
    for line_no, line in enumerate(src.split("\n"), start=lineno):
        if NBSP in line:
            yield f"{rel}:{line_no}: non-breaking space (U+00A0) in python block"
    try:
        compile(src, str(rel), "exec")
    except SyntaxError as exc:
        line_no = lineno + (exc.lineno or 1) - 1
        yield f"{rel}:{line_no}: SyntaxError {exc.msg}"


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
            problems.extend(block_problems(rel, lineno, src))
        self.assertTrue(checked > 0, "no python blocks found under docs/source")
        self.assertEqual(problems, [], "\n".join(problems))

    def test_py_fences_report_markdown_lines(self):
        """Quickstart uses the short alias. Do not also match console transcripts."""
        with TemporaryDirectory() as tmp:
            md = Path(tmp) / "guide.md"
            md.write_text(
                "# Guide\n```py\nx = 1\ny =\n```\n"
                "```{code-block} py\n# comment\nlabel = 'x\u00a0y'\n```\n"
                "```pycon\n>>> print(x)\n```\n",
                encoding="utf-8",
            )
            problems = []
            for path, lineno, src in iter_python_blocks(md.parent):
                problems.extend(block_problems(path.name, lineno, src))
        self.assertEqual(len(problems), 2, problems)
        self.assertTrue(problems[0].startswith("guide.md:4: SyntaxError"), problems)
        self.assertTrue(problems[1].startswith("guide.md:8: non-breaking space"), problems)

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
