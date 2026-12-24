"""Colab only. No benchmark launcher, credentials or service clients."""

import sys
import os
import subprocess
import time
import zipfile
import hashlib
import tempfile
import json
import uuid
import signal
from pathlib import Path


def pilot_start(package):
    from google.colab import drive, runtime

    work = Path(tempfile.mkdtemp(dir="/content", prefix="c14_"))
    with zipfile.ZipFile(package) as z:
        for name, expected in json.loads(z.read("checksums.json")).items():
            target = (work / name).resolve()
            if not target.is_relative_to(work):
                raise ValueError("Arşiv yolu")
            raw = z.read(name)
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
    if "A100" not in gpu:
        raise RuntimeError("A100 gerekli. Pilot başlatılmadı.")
    drive_root = Path("/content/drive/MyDrive")
    base = drive_root / "DocBenchTR-TAM"
    budget_file = base / "hours.json"
    budget = json.loads(budget_file.read_bytes())
    for lock in base.glob("*/running.json"):
        if time.time() - json.loads(lock.read_bytes())["updated"] < 240:
            raise RuntimeError("Başka oturum etkin")
    remaining = budget["initial"] - sum(
        s["charged_hours"] for s in budget["sessions"].values()
    )
    limit = min(2.0, remaining)
    if limit < 0.1:
        raise RuntimeError("Kalan süre yetersiz")
    print(
        gpu,
        "· Yalnız indeks pilotu · en fazla",
        round(limit, 2),
        "saat · bitince oturum kapatılır",
    )
    if input("Başlatmak için EVET yaz: ").strip().upper() != "EVET":
        return
    tag = uuid.uuid4().hex
    out = drive_root / "DocBenchTR-C14" / tag[:12]
    out.mkdir(parents=True)
    print("Drive:", out, flush=True)

    def write(p, b):
        tmp = p.with_suffix(".part")
        tmp.write_bytes(b)
        os.replace(tmp, p)

    start = time.time()
    session = dict(start=start, gpu=gpu, pilot="C14", charged_hours=0)
    budget["sessions"][tag] = session

    def pulse():
        now = time.time()
        elapsed = (now - start) / 3600
        session.update(
            updated=now, charged_hours=min(limit, elapsed), elapsed_hours=elapsed
        )
        write(budget_file, json.dumps(budget).encode())

    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "GEMINI_API_KEY",
            "COLIVARA_API_KEY",
            "QDRANT_API_KEY",
            "QDRANT_URL",
            "OPENSEARCH_URL",
        }
    }
    env.update(
        PYTHONPATH=str(work),
        PILOT_DIR=str(out),
        PYTHONUNBUFFERED="1",
        DBTR_DEVICE="cpu" if "40GB" in gpu else "cuda",
        TOKENIZERS_PARALLELISM="false",
    )

    def execute(args):
        pulse()
        proc = subprocess.Popen(args, cwd=work, env=env, start_new_session=True)
        try:
            while proc.poll() is None:
                left = start + limit * 3600 - time.time()
                if left <= 0:
                    raise TimeoutError("Pilot süresi doldu")
                try:
                    proc.wait(timeout=min(left, 20))
                except subprocess.TimeoutExpired:
                    pulse()
            if proc.returncode:
                raise RuntimeError("Pilot işlemi durdu")
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

    try:
        write(out / "DURUM.txt", b"Kurulum")
        print("Kurulum ve model hazırlığı...", flush=True)
        execute(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "vllm==0.35.0",
                "snowballstemmer==3.0.1",
            ]
        )
        execute([sys.executable, "pilot_c14.py"])
    except BaseException as exc:
        write(out / "DURUM.txt", ("Eksik koşu · " + type(exc).__name__).encode())
        raise
    finally:
        try:
            session["ended"] = time.time()
            pulse()
            if (out / "RAPOR.txt").exists():
                print((out / "RAPOR.txt").read_text(encoding="utf8"), flush=True)
            dest = out / "PILOT-SONUC.zip"
            with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
                for name in ("DURUM.txt", "RAPOR.txt", "OLCUM.json"):
                    if (out / name).is_file():
                        z.write(out / name, name)
            with zipfile.ZipFile(dest) as z:
                if z.testzip():
                    raise IOError("ZIP CRC")
            print("Sonuç:", dest, flush=True)
        finally:
            try:
                drive.flush_and_unmount()
            finally:
                runtime.unassign()


if __name__ == "__main__":
    pilot_start(globals()["paket"])
