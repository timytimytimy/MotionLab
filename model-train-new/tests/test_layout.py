"""Protect production imports and keep each historical study removable."""

import ast
import importlib.util
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "motionlab.experiments.studies"
STUDIES = ROOT.joinpath(*PREFIX.split("."))


def targets(path):
    """Include lazy and relative imports, decorators and package initializers."""
    package = ".".join(path.relative_to(ROOT).parent.parts)
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = "." * node.level + (node.module or "")
            base = importlib.util.resolve_name(base, package)
            yield from (f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Catch literal import_module(), subprocess and file-based workarounds.
            if node.value == "studies" and path.parent != ROOT / "tests":
                yield PREFIX
            for match in re.finditer(r"(?<!\w)studies[./\\](\w+)", node.value):
                yield PREFIX + "." + match[1]


class Boundaries(unittest.TestCase):
    def test_production_and_studies_are_independent(self):
        files = [ROOT / "train.py"]
        for folder in ("motionlab", "cloud", "tests"):
            files.extend((ROOT / folder).rglob("*.py"))
        for path in files:
            if path == Path(__file__).resolve():
                continue
            owner = None
            if path.is_relative_to(STUDIES):
                local = path.relative_to(STUDIES)
                if len(local.parts) > 1:
                    owner = local.parts[0]
            for target in targets(path):
                if target == PREFIX or target.startswith(PREFIX + "."):
                    other = target[len(PREFIX) :].strip(".").split(".")[0]
                    self.assertTrue(
                        owner and other in {owner, "_shared"},
                        f"{path.relative_to(ROOT)} depends on {target}",
                    )
        for script in (ROOT / "cloud").rglob("*.sh"):
            self.assertNotIn("studies", script.read_text(), script)

    def test_no_flat_tree_or_private_python_path(self):
        self.assertFalse((ROOT / "src").exists())
        self.assertTrue((ROOT / "configs" / "defaults.toml").is_file())
        for path in (ROOT / "motionlab").rglob("*.py"):
            self.assertNotIn("sys.path.insert(", path.read_text(), path)
            self.assertNotIn("sys.path.append(", path.read_text(), path)
