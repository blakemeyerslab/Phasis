from __future__ import annotations

import argparse
import pathlib
import unittest

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = None

from phasis import __version__
from phasis.cli import build_parser


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class VersioningTests(unittest.TestCase):
    def test_package_version_is_2_8_4(self):
        self.assertEqual(__version__, "2.8.9")

    def test_cli_version_reports_2_8_4(self):
        parser = build_parser()
        version_actions = [action for action in parser._actions if isinstance(action, argparse._VersionAction)]
        self.assertEqual(len(version_actions), 1)
        self.assertIn("2.8.9", version_actions[0].version)

    @unittest.skipIf(tomllib is None, "tomllib needs Python 3.11 or newer")
    def test_pyproject_and_readme_release_metadata_match(self):
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject["project"]["version"], "2.8.9")
        self.assertEqual(pyproject["project"]["requires-python"], ">=3.10")
        self.assertIn("numpy>=1.26.4", pyproject["project"]["dependencies"])
        self.assertIn("scikit-learn>=1.3.2", pyproject["project"]["dependencies"])
        self.assertIn("pandas<4", pyproject["project"]["dependencies"])
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("**Version:** v2.8.9", readme_text)
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn("## 2.8.9", changelog)


if __name__ == "__main__":
    unittest.main()
