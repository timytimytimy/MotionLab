from pathlib import Path
import tempfile, hashlib, zipfile, unittest
from d0_archive import audit, inspect


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "test.zip"

    def pack(self, entries):
        with zipfile.ZipFile(self.path, "w") as z:
            for name in entries:
                z.writestr(name, b"x" * 512)
        return hashlib.md5(self.path.read_bytes(), usedforsecurity=False).hexdigest()

    def test_inventory(self):
        h = self.pack(["a/b.C3D", "__MACOSX/._b.C3D", "notes.txt"])
        x = inspect(self.path, h)
        self.assertEqual((x["c3d"], x["files"]), (1, 2))
        self.assertEqual(list(self.root.iterdir()), [self.path])
        with self.assertRaises(ValueError):
            inspect(self.path, "bad")

    def test_optical(self):
        h = self.pack(["1/Squat.trc", "2/Walk.trc", "__MACOSX/._Squat.trc"])
        x = inspect(self.path, h)
        self.assertEqual((x["trc"], x["squat_trc"], x["c3d"]), (2, 1, 0))

    def test_mix(self):
        (self.root / "02_markerbased_data.zip").touch()
        with self.assertRaisesRegex(ValueError, "isolate"):
            audit(self.root)

    def test_path(self):
        for names in [["a.C3D", "A.c3d"], ["../x"], ["/x"], ["a\\..\\b"]]:
            with self.assertRaises(ValueError):
                inspect(self.path, self.pack(names))
