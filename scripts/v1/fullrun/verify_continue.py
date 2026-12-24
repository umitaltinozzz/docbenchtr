"""Offline continuation, recovery and rubric checks. No GPU or services."""

from pathlib import Path
import os
import sys
import tempfile
import zipfile
from baslat import unpack
from build_continue import DEST, ROOT


def check(work):
    run = unpack(DEST, work)
    for p in work.rglob("*.py"):
        compile(p.read_bytes(), str(p), "exec")
    sys.path.insert(0, str(work))
    os.chdir(work)
    sys.modules.pop("state", None)
    from state import Journal, inherit, Wait
    from engine import Flow, summarize, human_systems

    j = Journal(work / "out", run)
    inherit(j, "seed.json")
    assert (
        len(j.data) == 36735
        and j.counts["judge"]["done"] == 0
        and not j.counts["compressed_judge"]
    )
    assert j.counts["answer"]["done"] == 9670 and j.counts["compression"]["done"] == 675
    assert j.data["lock/human_external"]["value"] == []
    other = Journal(j.root, run)
    inherit(other, "seed.json")
    assert other.data == j.data and not other.bad
    assert len(list(j.root.glob("work-*"))) == 1
    f = Flow(other)
    assert len(human_systems(other)) == 19 and f.k == 30
    summarize(other)
    j.snapshot(work / "result.zip")
    restore = Journal(work / "recover", run)
    inherit(restore, "seed.json")
    with zipfile.ZipFile(work / "result.zip") as z:
        restore.restore(z)
        restore.restore(z)
    assert restore.data == j.data and not restore.bad

    class Fake:
        usage = {}

        def reset(self, *args):
            pass

        def obj(self, prompt, n, schema):
            assert schema["additionalProperties"] is False
            return dict(grade=2, faithfulness="supported", refusal=False)

    f.chat = Fake()
    for a in [True, False]:
        k = next(k for k in f.ids["test"] if f.gold[k]["answerable"] == a)
        r = f.evaluate(
            "none", k, ([], {}), dict(text="Verilen sayfalarda bu bilgi yok.")
        )
        assert r["refusal"] and r["grade"] == (0 if a else 2)

    def bad():
        raise ValueError()

    try:
        f.record("judge/none/test", bad)
    except Wait:
        pass
    else:
        raise AssertionError()
    assert "judge/none/test" not in other.data
    from state import PREVIOUS, import_previous, read
    from unittest.mock import patch
    from types import SimpleNamespace
    from variants import gemini

    old = Journal(work / PREVIOUS[:16], PREVIOUS)
    old.add("dev/21/synthetic", dict(status="done", pages=[1]))
    old.snapshot(work / "SONUC-DEVAM.zip")
    old.add("dev/18/synthetic", dict(status="overflow"))
    import_previous(restore, work)
    import_previous(restore, work)
    assert restore.data["migration/session3"]["value"]["added"] == 2
    assert Journal(restore.root, run).data == restore.data

    def good():
        return dict(
            grade=1,
            faithfulness="supported",
            grounded=True,
            refusal=False,
            judge_version=2,
        )

    def retry():
        if f.judge_limit == 160:
            raise ValueError("Empty or truncated output")
        return good()

    f.judge_batch(
        [("judge/none/bad", bad), ("judge/none/retry", retry), ("judge/none/ok", good)]
    )
    assert "judge/none/bad" not in other.data and other.counts["judge"]["done"] == 2
    assert list(read(other.root / "judge_pending.json")) == ["judge/none/bad"]
    f.judge_batch([("judge/none/bad", good)])
    assert read(other.root / "judge_pending.json") == {}
    with (
        patch.dict(os.environ, {"GEMINI_API_KEY": "mock"}),
        patch("time.sleep") as sleep,
        patch(
            "requests.post",
            side_effect=[
                SimpleNamespace(status_code=429, headers={}),
                SimpleNamespace(
                    status_code=200, json=lambda: {"embedding": {"values": [1, 0]}}
                ),
            ],
        ),
    ):
        assert gemini({"text": "test"}).tolist() == [1, 0]
        sleep.assert_called_once_with(15)
    from operations import require_lock
    from state import SOURCES, migrate_all
    from reporting import report

    assert require_lock(other)["rrf_k"] == 30
    for i, source in enumerate(list(SOURCES)[1:]):
        prev = Journal(work / source[:16], source)
        prev.add(f"dev/21/synthetic{i}", dict(status="done", pages=[1]))
    from state import YEREL_C4

    assert prev.run == YEREL_C4
    prev.add("index/old-parallel", dict(status="done", value={"text": "test"}))
    for system in ("7", "10", "13", "14"):
        prev.add(f"main/{system}/synthetic", dict(status="done", pages=[1]))
        prev.add(f"answer/{system}/synthetic", dict(status="done", text="dummy"))
    migrate_all(restore, work)
    assert restore.data["migration/yerel"]["value"]["excluded_c4"] == 9
    assert "index/old-parallel" not in restore.data
    assert "main/10/synthetic" not in restore.data
    assert require_lock(restore)["index_concurrency"] == 1
    n = len(restore.data)
    migrate_all(restore, work)
    assert n == len(restore.data) and all(
        f"dev/21/synthetic{i}" in restore.data for i in range(4)
    )
    assert not any(k.startswith("judge/") for k in restore.data)
    report(Flow(j))
    import subprocess
    from operations import PLAN

    env = dict(
        os.environ,
        DBTR_ROOT=str(j.root),
        DBTR_RUN=run,
        DBTR_ENABLED="",
        PYTHONPATH=str(work),
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="-1",
    )
    for phase, names in PLAN[:5]:
        env["DBTR_SYSTEMS"] = " ".join(names)
        subprocess.run(
            [sys.executable, "engine.py", "check", phase],
            env=env,
            check=True,
            timeout=90,
        )
        assert read("needed.json") is True, phase
    print("Packaged CPU checks OK: judge, visual, qwen, ocr, answers")
    assert (j.root / "metrics.json").exists()
    print(
        "Seed 36735 · answers 10345 · migrations 5 · C4 exclusion OK · resume and report OK"
    )
    print("OK", run[:16], len(other.data), f.k, len(human_systems(other)))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT / "report/out") as folder:
        try:
            check(Path(folder).resolve())
        finally:
            os.chdir(ROOT)
