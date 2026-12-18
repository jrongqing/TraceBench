from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from tracebench.golden_runner import _RunDirectoryLock


class GoldenRunnerLockTests(unittest.TestCase):
    def test_second_writer_to_the_same_run_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            first = _RunDirectoryLock(output)
            first.__enter__()
            try:
                with self.assertRaisesRegex(RuntimeError, "already writing"):
                    with _RunDirectoryLock(output):
                        pass
            finally:
                first.__exit__()
            with _RunDirectoryLock(output):
                pass


if __name__ == "__main__":
    unittest.main()
