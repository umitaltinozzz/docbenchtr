"""Build the private third-session package from two pinned, read-only archives."""

import json
import zipfile
from pathlib import Path
from state import Journal, enc, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DIR = ROOT / "colab/v1"
OLD = "ce31c9df20e155bd8d369481b2c24c785d86f546aff3a8b882f00a16300c2fcd"
SOURCE = "80a82dd80b6f32c0020f1fb4e0b6f7a1f5b9a112fd66d468ecfcc3ec155a3ae4"
RESULT = ROOT / "report/out/a100-20261223-80a82dd8/SONUC.zip"
DEST = DIR / "DocBenchTR-YEREL-C1.zip"


def seed():
    if sha(RESULT.read_bytes()) != SOURCE:
        raise ValueError("Unexpected source")
    j = Journal.__new__(Journal)
    from collections import defaultdict, Counter

    j.run, j.data, j.bad, j.counts = OLD, {}, 0, defaultdict(Counter)
    with zipfile.ZipFile(RESULT) as z:
        for n in z.namelist():
            if n.endswith(".jsonl"):
                with z.open(n) as f:
                    j.load(f)
    if (
        j.bad
        or len(j.data) != 48052
        or j.data["lock/human_external"]["value"] != []
        or j.data["lock/settings"]["value"]["answer_concurrency"] != 1
    ):
        raise ValueError("Unexpected checkpoint")
    rows = {}
    for k, v in j.data.items():
        if k.startswith(
            (
                "judge/",
                "compressed_judge/",
                "human/",
                "index/",
                "dev/18/",
                "axis/axis-paddleocr/",
                "view/paddleocr/",
                "build/axis-paddleocr/",
            )
        ):
            continue
        if k.startswith("answer/") and v["status"] != "done":
            continue
        rows[k] = v
    if sum(k.startswith(("answer/", "compression/")) for k in rows) != 10345:
        raise ValueError("answers")
    print(len(rows), "inherited")
    return enc(dict(source=SOURCE, run=OLD, rows=rows))


def build():
    tmp = DEST.with_suffix(".pending")
    hashes = {}
    with (
        zipfile.ZipFile(DIR / "DocBenchTR-TAM.zip") as z,
        zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as w,
    ):
        manifest = z.read("checksums.json")
        if sha(manifest) != OLD:
            raise ValueError("Unexpected package")

        def add(name, data):
            hashes[name] = sha(data)
            w.writestr(name, data)

        for name, h in json.loads(manifest).items():
            raw = z.read(name)
            if sha(raw) != h:
                raise ValueError(name)
            if "/" not in name and name.endswith(".py"):
                raw = (HERE / name).read_bytes()
            if name == "docbenchtr/v1/systems/tree.py":
                raw = (ROOT / name).read_bytes()
            if name == "KILAVUZ.md":
                raw = (HERE / "YEREL-C1.md").read_bytes()
            add(name, raw)
        add("seed.json", seed())
        report = ROOT / "report/out/kontrol-3cea02e5679a9cde.txt"
        raw = report.read_bytes()
        if (
            sha(raw)
            != "12765de4d857cff3742b9674e6683cfe33751f5b05dc61a3691df0683d60e0a8"
        ):
            raise ValueError("Preflight report mismatch")
        lines = [x.split() for x in raw.decode("utf8").splitlines() if x.strip()]
        failed = [x[2] for x in lines if x[1] == "HATA"]
        if sum(x[1] == "GEÇTİ" for x in lines) != 43 or len(set(failed)) != 8:
            raise ValueError("Control counts")
        add("prior-checks.json", enc(dict(failed=failed, source=sha(raw), passed=43)))
        add("operations.py", (HERE / "operations.py").read_bytes())
        add("preflight.py", (HERE / "preflight.py").read_bytes())
        w.writestr("checksums.json", enc(hashes))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():
            raise ValueError("CRC")
    tmp.replace(DEST)
    print(sha(enc(hashes))[:16], DEST.stat().st_size, sha(DEST.read_bytes()))


if __name__ == "__main__":
    build()
