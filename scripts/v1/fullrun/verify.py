"""Offline contract tests for packed code. Synthetic model outputs never enter the real journal."""

# ruff: noqa: E402
import sys
import os
import zipfile
import uuid
import json
import io
import contextlib
import shutil
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
ZIP = ROOT / "colab/v1/DocBenchTR-TAM.zip"
sys.path.insert(0, str(ZIP))
if "--working-tree" in sys.argv:
    sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from state import Journal, read, sha, validate
from engine import (
    Flow,
    plan,
    SYSTEMS,
    EXTRA,
    TUNE,
    ARMS,
    BASE,
    TEXT,
    OCR,
    REST,
    CHAT_AX,
    VIS,
    Document,
    RetrievalRequest,
    verdict,
)
from reporting import report, agreement
from docbenchtr.v1.chunking.structure import ChunkUnit
from docbenchtr.v1.chunking.windows import SimpleTokenizer
from docbenchtr.v1.llm.budget import LLMResponse


class Fake:
    def __init__(self, j):
        self.tk = SimpleTokenizer()
        self.j = j
        self.reset()

    def reset(self, *args):
        self.usage = dict(calls=0)

    def window(self, units):
        return iter(units)

    def array(self, ts, method="e5"):
        return [[1.0, len(t) % 13 + 1.0] for t in ts]

    def index(self, j, p, n=1):
        return (
            '{"entities":["örnek","metin"],"relations":[["örnek","metin"]]}'
            if "entities" in p
            else "örnek"
        )

    def generate(self, *a, **kw):
        return LLMResponse(
            text='{"action":"final","ranked_pages":[1],"cited_pages":[1]}',
            input_tokens=1,
            output_tokens=1,
        )

    def tokens(self, *a):
        return 32

    def ask(self, *args):
        return "örnek [Sayfa 1]"

    def obj(self, *args):
        return dict(
            terms=["örnek"],
            pages=[1],
            sufficient=True,
            selected_pages=[1],
            confidence="high",
            keep_pages=[1],
            grade=2,
            faithfulness="partially_supported",
            refusal=False,
        )

    def cross(self, q, t):
        return len(t)


def tests(folder):
    with zipfile.ZipFile(ZIP) as z:
        for n, d in json.loads(z.read("checksums.json")).items():
            assert sha(z.read(n)) == d, n
            if (
                n.startswith(("inputs/", "chunks/", "olm/", "tika/"))
                or n == "human.html"
            ):
                z.extract(n, folder)
    os.chdir(folder)
    db = Path("dry")
    j = Journal(db, "fake")
    f = Flow(j)
    assert (
        len(f.registry.systems)
        == sum(s["implementation_resolvable"] for s in f.registry.systems)
        == 21
    )
    assert (
        len(f.requests) == 750 and len(f.ids["dev"]) == 75 and len(f.ids["test"]) == 675
    )
    assert set(SYSTEMS) == set(BASE + TEXT + VIS) and set(EXTRA) == set(
        REST + OCR + CHAT_AX
    )
    jobs = [
        (phase, s, k)
        for s in SYSTEMS + EXTRA + TUNE
        for phase, group in plan(s, f.ids)
        for k in group
    ]
    assert len(set(jobs)) == len(jobs) == 32100 + 1575 + 225
    assert len(ARMS) * len(f.ids["test"]) == 15525
    print("plan ok", len(jobs))
    for doc, v in f.sources.items():
        code = v["code"]
        assert len(read("tika/" + code + ".json")) == len(f.docs[doc])
        assert set(map(int, read("olm/" + code + ".json"))) == set(v["ocr"])
        for row in read("chunks/" + code + ".json"):
            unit = ChunkUnit(**row)
            assert unit.document_id == doc and unit.page_number in f.docs[doc]
    for k in f.ids["dev"][:2]:
        j.add("grid/rrf-60/" + k, dict(status="done", pages=[1]))
    j.log.open("ab").write(b"partial")
    j = Journal(db, "fake")
    assert len(j.data) == 2 and j.bad == 1
    f = Flow(j)
    calls = []

    def runner(s, doc, visual):
        def inner(req):
            calls.append(req)
            return SimpleNamespace(
                error_reason=None,
                status="completed",
                final_ranked_pages=[1],
                budget_exhausted=False,
                latency_ms=1,
            )

        return inner

    f.runner = runner
    with contextlib.redirect_stdout(io.StringIO()):
        f.methods(TUNE)
        f.lock()
        f.method("1")
        f.method("1")
    assert len(calls) == 223 + 750 and f.k == 60, len(calls)
    j.snapshot(Path("result.zip"))
    new = Journal("backup", "fake")
    with zipfile.ZipFile("result.zip") as z:
        new.restore(z)
        new.restore(z)
    assert new.data == j.data
    with zipfile.ZipFile("result.zip") as z:
        wrong = Journal("other", "wrong")
        wrong.restore(z)
        assert not wrong.data
    assert len(Journal("backup", "fake").data) == len(new.data)
    print("cutoff + snapshot + duplicate + run isolation ok")
    idx = Fake(j)
    f.chat = idx
    req = RetrievalRequest("örnek", "d")
    pages = {i: f"örnek metin {i}" for i in range(1, 6)}
    units = [ChunkUnit("c" + str(p), "d", p, text) for p, text in pages.items()]
    doc = Document(idx, "d", pages, units, 60, chat=idx)
    for s in (
        BASE
        + TEXT
        + CHAT_AX
        + [
            "axis-section_filter",
            "axis-field_filter_noop",
            "axis-reference_filter",
            "axis-cross_encoder_rerank",
        ]
    ):
        doc.prepare(s)
        result = doc.run(s, req)
        assert result.status == "completed", (s, result)
        assert set(result.final_ranked_pages) <= set(pages)
    print("18 adapters + query, metadata and rerank contracts ok")
    for k in f.ids["test"][:50]:
        for s in ["1", "2"]:
            if s == "2":
                j.add("main/2/" + k, dict(status="done", pages=[1]))
            ev = f.evidence(s, k)
            f.record("answer/" + s + "/" + k, lambda: f.produce(s, k, ev))
            f.record(
                "judge/" + s + "/" + k,
                lambda: f.evaluate(s, k, ev, j.data["answer/" + s + "/" + k]),
            )
    assert all(verdict(v) for v in j.data.values())
    report(f)
    assert not (db / "UMIT-100.html").exists() and "human/sample" not in j.data
    assert read(db / "metrics.json")["coverage"]["2"]["missing"] == 625
    assert read(db / "metrics.json")["human"]["remaining"]["2"] == 625
    outcome = read(db / "question_scores.json")["answer_outcomes"]["1"][k]
    assert outcome["faithfulness"] == "partially_supported"
    key = "judge/1/" + k
    assert j.data[key]["grounded"] is False
    assert not validate(key, dict(j.data[key], faithfulness="invalid"))
    assert not validate(key, dict(j.data[key], grounded=True))
    from unittest.mock import patch

    # Simulate terminal failures without writing thousands of synthetic rows to disk.
    j.once("lock/human_external", lambda: ["20"])
    for s in SYSTEMS:
        if s == "21":
            continue
        if s == "20":
            report(f)
            assert read(db / "metrics.json")["human"]["remaining"] == {"20": 675}
            assert "human/sample" not in j.data
        for k in f.ids["test"]:
            for phase in ("answer", "judge"):
                key = f"{phase}/{s}/{k}"
                if key not in j.data:
                    j.add(key, dict(status="failed", error="upstream failure"), False)
    assert report(f)["human_judges_remaining"] == 0
    sample = j.data["human/sample"]["value"]
    report(f)
    assert j.data["human/sample"]["value"] == sample
    html = (db / "UMIT-100.html").read_text("utf8")
    data = json.loads(html.split("const data=")[1].split(", el=id")[0])
    assert len(data["cards"]) == 100 and "grade" not in data["cards"][0]
    assert agreement([(0, 0), (1, 1), (2, 2)]) == 1
    assert "human/agreement" not in j.data
    print("100 anonymous cards and pending human gate ok")
    import engine

    sim = Flow(Journal("simulation", "sim"))
    sim.ids = {
        "dev": [next(k for k in f.ids["dev"] if f.gold[k]["answerable"])],
        "test": f.ids["stable"][:2],
        "stable": f.ids["stable"][:1],
    }
    sim.runner = runner
    with (
        patch.object(engine, "Visual", lambda *a: True),
        patch.object(engine, "server", lambda *a: contextlib.nullcontext(idx)),
        patch.dict(os.environ, QDRANT_URL="mock", OPENSEARCH_URL="mock"),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        phases = ["base", "axes", "qwen", "visual", "ocr", "qwen", "judge"]
        for stage in phases:
            sim.run(stage)
        assert not sim.blocks, sim.blocks
        for stage, n in dict(
            grid=3,
            dev=21,
            main=42,
            rep1=12,
            rep2=12,
            axis=46,
            answer=46,
            judge=46,
            compression=2,
            compressed_judge=2,
        ).items():
            assert sim.j.counts[stage]["done"] == n, (stage, sim.j.counts[stage])
        before = len(calls), len(sim.j.data)
        sim.j = Journal("simulation", "sim")
        for stage in phases:
            sim.run(stage)
        assert before == (len(calls), len(sim.j.data))
        assert not report(sim)["completed"]
    print("all stages simulated, no duplicate calls on second run")
    if "--working-tree" not in sys.argv:
        import subprocess
        from baslat import unpack

        target = folder / "colab"
        version = unpack(ZIP, target)
        env = dict(
            os.environ,
            DBTR_ROOT=str(folder / "run"),
            DBTR_RUN=version,
            PYTHONPATH=str(target),
        )
        for secret in [
            "COLIVARA_API_KEY",
            "GEMINI_API_KEY",
            "QDRANT_URL",
            "OPENSEARCH_URL",
        ]:
            env.pop(secret, None)
        for cmd in [["engine.py", "check", "base"], ["reporting.py"]]:
            subprocess.run([sys.executable, *cmd], env=env, cwd=target, check=True)
        assert (
            read(target / "needed.json") and len(read(folder / "run/pending.json")) == 4
        )
        print("clean extraction, preflight, access gates and report ok")
        import baslat
        import signal

        base = folder / "drive/MyDrive/DocBenchTR-TAM"
        base.mkdir(parents=True)
        backup = Journal("offsite", version)
        backup.add("grid/rrf-60/" + f.ids["dev"][0], dict(status="done", pages=[1]))
        backup.snapshot(base / "GERI-YUKLE.zip")

        def local_path(s):
            return (
                folder / s[9:]
                if isinstance(s, str) and s.startswith("/content/")
                else Path(s)
            )

        google = SimpleNamespace(drive=SimpleNamespace(), runtime=SimpleNamespace())
        with (
            patch.dict(sys.modules, {"google.colab": google}),
            patch.object(baslat, "Path", local_path),
            patch.object(baslat, "unpack", return_value=version),
            patch.object(baslat.tempfile, "mkdtemp", return_value=str(target)),
            patch.object(os, "killpg", lambda *a: None, create=True),
            patch.object(signal, "SIGKILL", 9, create=True),
        ):
            for _ in range(3):
                baslat.run_colab(ZIP, {"report_only": True})
                assert (
                    read(base / version[:16] / "status.json")["remaining"]["grid"]
                    == 224
                )
                assert (base / "DURUM.txt").exists()
                with zipfile.ZipFile(base / "SONUC.zip") as z:
                    assert not z.testzip()
        print(
            "launcher report mode three times with emulated Drive and recovered backup ok"
        )


if __name__ == "__main__":
    folder = ROOT / "report/out" / ("fullrun-check-" + uuid.uuid4().hex)
    folder.mkdir()
    try:
        tests(folder)
    finally:
        os.chdir(ROOT)
        if folder.parent == ROOT / "report/out" and folder.name.startswith(
            "fullrun-check-"
        ):
            shutil.rmtree(folder)
