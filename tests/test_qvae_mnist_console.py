"""Exercise the MNIST console logger without importing the training pipeline."""

from contextlib import closing
import io
import logging
from pathlib import Path
import runpy
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/logging.py"


class TestConsoleEncoding(unittest.TestCase):
    """Redirected output must not lose a whole record or alter other handlers."""

    def test_output_path(self):
        get_console_handler = runpy.run_path(str(SOURCE))["get_console_handler"]
        path = "输出/批次-🚀"
        record = logging.LogRecord("trainer", logging.INFO, "", 0,
                                   "Results saved to %s", (path,), None)

        for encoding, errors, expected in (
            ("cp936", "surrogateescape", r"输出/批次-\U0001f680"),
            ("cp1252", "strict", r"\u8f93\u51fa/\u6279\u6b21-\U0001f680"),
            ("utf-8", "strict", path),
            ("cp936", "replace", "输出/批次-?"),
        ):
            with self.subTest(encoding=encoding, errors=errors):
                buffer = io.BytesIO()
                with io.TextIOWrapper(buffer, encoding=encoding, errors=errors) as stream:
                    with closing(get_console_handler()) as handler:
                        handler.setStream(stream)
                        handler.handle(record)
                    line = buffer.getvalue().decode(encoding).rstrip()
                    self.assertTrue(line.endswith(f"Results saved to {expected}"), line)
                self.assertEqual(record.getMessage(), f"Results saved to {path}")
