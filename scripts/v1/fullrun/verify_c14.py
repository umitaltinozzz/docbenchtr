"""Exercise the packaged pilot with offline model responses."""

import os
import sys
import tempfile
import zipfile
import json
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[3]
with tempfile.TemporaryDirectory(dir=root / "report/out") as tmp:
    try:
        os.chdir(tmp)
        sys.path.insert(0, tmp)
        with zipfile.ZipFile(root / "colab/v1/DocBenchTR-C14.zip") as z:
            assert not z.testzip()
            for n, h in json.loads(z.read("checksums.json")).items():
                assert hashlib.sha256(z.read(n)).hexdigest() == h
                assert n not in ["engine.py", "baslat.py", "seed.json"]
                z.extract(n)
        import pilot_c14 as pilot
        from test_local import backend, index
        from state import Journal, read
        from unittest.mock import patch
        from concurrent.futures import ThreadPoolExecutor

        docs = read("dev.json")
        assert len(docs) == 2 and sum(len(d["queries"]) for d in docs) == 4
        out = Path(tmp) / "out"
        out.mkdir()
        fake = index(Path(tmp), Journal("init", "init"))
        widths = []

        def pool(max_workers):
            widths.append(max_workers)
            return ThreadPoolExecutor(max_workers=max_workers)

        def model(prompt):
            if "entities" in prompt:
                return '{"entities":["ankara"],"relations":[]}'
            if "terms" in prompt:
                return '{"terms":["ankara"]}'
            return "ankara son"

        with backend(model), patch("concurrent.futures.ThreadPoolExecutor", pool):
            pilot.run(fake, docs, out, Path("trial"))
        result = read(out / "OLCUM.json")
        print((out / "RAPOR.txt").read_text(encoding="utf8"))
        assert set(widths) == {1, 4} and not result["errors"]
        for perdoc in result["rows"].values():
            for rows in perdoc.values():
                assert (
                    len(rows) == 3
                    and pilot.compare(rows["C1"], rows["C4"])["rank"] == 0
                )
        a = dict(hashes=["a", None], queries={"x": dict(top5=[1, 2], recall=1)})
        b = dict(hashes=["b", "c"], queries={"x": dict(top5=[2, 1], recall=1)})
        dif = pilot.compare(a, b)
        assert (dif["changed"], dif["invalid"], dif["rank"], dif["sets"]) == (
            1,
            1,
            1,
            0,
        )
        print("PASS 24/24 · widths 1,4 · comparison checks OK")
    finally:
        os.chdir(root)
