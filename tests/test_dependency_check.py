from __future__ import annotations

import unittest
from unittest import mock

from phasis.stages import dependency_check


class DependencyCheckTests(unittest.TestCase):
    def _run_check(self, version_info):
        with (
            mock.patch.object(dependency_check.sys, "version_info", version_info),
            mock.patch.object(dependency_check, "_has_executable", return_value=True),
            mock.patch.object(dependency_check, "validate_runtime_samtools"),
        ):
            return dependency_check.checkDependency()

    def test_accepts_python_310_and_newer(self):
        for version in ((3, 10, 0), (3, 12, 0), (3, 13, 0), (3, 15, 2), (4, 0, 0)):
            with self.subTest(version=version):
                self.assertIsNone(self._run_check(version))

    def test_rejects_python_older_than_310_with_status_1(self):
        with self.assertRaises(SystemExit) as raised:
            self._run_check((3, 9, 18))
        self.assertEqual(raised.exception.code, 1)

    def test_missing_hisat2_exits_with_status_1(self):
        with (
            mock.patch.object(dependency_check.sys, "version_info", (3, 12, 0)),
            mock.patch.object(dependency_check, "_has_executable", return_value=False),
            mock.patch.object(dependency_check, "validate_runtime_samtools"),
        ):
            with self.assertRaises(SystemExit) as raised:
                dependency_check.checkDependency()
        self.assertEqual(raised.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
