"""A small, dev-only subset of the exact local run package."""

import json
from zipfile import ZipFile, ZIP_DEFLATED
from build_continue import DIR, HERE
from state import enc, sha

SOURCE = "ee7854c0866c7abce360cd66fc5edd95553a5abce9d54d3b1e7c0416a90dbe46"
DEST = DIR / "DocBenchTR-C14.zip"
CODES = ("H01", "F03_ALT_SAYISTAY")


def build():
    files = {}
    with ZipFile(DIR / "DocBenchTR-YEREL.zip") as z:
        raw = z.read("checksums.json")
        if sha(raw) != SOURCE:
            raise ValueError("source")
        manifest = json.loads(raw)

        def get(name):
            data = z.read(name)
            if sha(data) != manifest[name]:
                raise ValueError(name)
            return data

        def data(n):
            return json.loads(get("inputs/" + n + ".json"))

        for n in manifest:
            if (
                n.startswith("docbenchtr/")
                and n.endswith(".py")
                or n in ("models.py", "operations.py", "state.py", "retrieval.py")
            ):
                files[n] = get(n)
        # Retain the production batch algorithm. Change the width only in this archive.
        code = files["models.py"].decode()
        edits = {
            "ThreadPoolExecutor(max_workers=4)": "ThreadPoolExecutor(max_workers=self.width)",
            "range(0, len(jobs), 4)": "range(0, len(jobs), self.width)",
            "jobs[start : start + 4]": "jobs[start : start + self.width]",
        }
        for a, b in edits.items():
            if code.count(a) != 1:
                raise ValueError(a)
            code = code.replace(a, b)
        files["models.py"] = code.encode()
        src = data("sources")
        ids = data("ids")
        queries = data("requests")
        gold = data("evaluation")
        chosen = []
        for code in CODES:
            doc = next(k for k, v in src.items() if v["code"] == code)
            keys = [k for k in ids["dev"] if queries[k]["document_id"] == doc]
            assert len(keys) == 2 and not set(keys).intersection(ids["test"])
            chosen.append(
                dict(
                    code=code,
                    doc=doc,
                    pages=data(code),
                    units=json.loads(get("chunks/" + code + ".json")),
                    queries={k: queries[k] for k in keys},
                    targets={
                        k: gold[k]["evidence_groups"] if gold[k]["answerable"] else None
                        for k in keys
                    },
                )
            )
        files["dev.json"] = enc(chosen)
    for n in ("pilot_c14.py", "start_c14.py"):
        files[n] = (HERE / n).read_bytes()
    files["checksums.json"] = enc({n: sha(v) for n, v in files.items()})
    tmp = DEST.with_suffix(".pending")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for n, b in sorted(files.items()):
            if n.endswith(".py"):
                compile(b, n, "exec")
            z.writestr(n, b)
    with ZipFile(tmp) as z:
        assert not z.testzip()
    tmp.replace(DEST)
    print(DEST.name, DEST.stat().st_size, sha(DEST.read_bytes()))


if __name__ == "__main__":
    build()
