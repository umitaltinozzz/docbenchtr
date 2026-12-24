"""One private Colab archive. No local execution, no automatic purchases."""

import os
import sys
import time
import subprocess
import signal
import uuid
import shutil
import json
import zipfile
import tempfile
import hashlib
from pathlib import Path


def unpack(package, work):
    with zipfile.ZipFile(package) as z:
        manifest = z.read("checksums.json")
        run = hashlib.sha256(manifest).hexdigest()
        for name, digest in json.loads(manifest).items():
            target = (work / name).resolve()
            if not target.is_relative_to(work):
                raise ValueError(name)
            raw = z.read(name)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Bozuk dosya " + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    return run


def run_colab(package, options):
    from google.colab import drive, runtime

    package = Path(package).resolve()
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    base = Path("/content/drive/MyDrive/DocBenchTR-TAM")
    base.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(dir="/content", prefix="dbtrfull_"))
    run = unpack(package, work)
    sys.path.insert(0, str(work))
    from state import Journal, read, save, put, replace_file

    out = base / run[:16]
    out.mkdir(exist_ok=True)
    print("Drive:", out)
    continuation = (work / "seed.json").is_file()
    suffix = "-YEREL-C1" if continuation else ""
    setup = base / ("DocBenchTR-YEREL-C1.zip" if continuation else "DocBenchTR-TAM.zip")

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()

    if package != setup.resolve() and (
        not setup.is_file() or digest(setup) != digest(package)
    ):
        tmp = base / ("setup-" + uuid.uuid4().hex)
        shutil.copyfile(package, tmp)
        with zipfile.ZipFile(tmp) as copied:
            if (
                copied.testzip()
                or hashlib.sha256(copied.read("checksums.json")).hexdigest() != run
            ):
                raise IOError("Drive kurulum kopyası doğrulanamadı")
        replace_file(tmp, setup)
    lock = out / "running.json"
    if lock.exists() and time.time() - read(lock)["updated"] < 240:
        raise RuntimeError(
            "Etkin çalışma var. Kopma olduysa son kalp atışından 4 dakika sonra yeniden başlat."
        )
    if continuation:
        from state import SOURCES

        for previous in SOURCES:
            old_lock = base / previous[:16] / "running.json"
            if old_lock.is_file() and time.time() - read(old_lock)["updated"] < 240:
                raise RuntimeError("Önceki oturum etkin. Kapanış kaydını bekle.")
    from operations import PLAN, REMOTE, enabled, meter, private_error, fatal, redact
    from preflight import log, diagnostic

    tag = uuid.uuid4().hex

    def pulse():
        if (
            lock.exists()
            and read(lock)["tag"] != tag
            and time.time() - read(lock)["updated"] < 240
        ):
            raise RuntimeError("Eşzamanlı oturum")
        now = time.time()
        save(lock, dict(tag=tag, updated=now))
        if not summary_only:
            meter(sess, allowed, now)
            save(base / "hours.json", budget)
            save(out / "usage.json", budget)

    summary_only = options.get("report_only", False)
    gpu = "report"
    if not summary_only:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip()
        if "A100" not in gpu:
            raise RuntimeError("A100 gerekli. Başka kartta deney başlatılmadı.")
    if (base / "hours.json").exists():
        budget = read(base / "hours.json")
    else:
        hours = options.get("remaining_hours")
        if hours is None and not summary_only:
            hours = input(
                "Önceki oturumları düş. 40 saatlik toplam bütçeden kaç A100 saati kaldı? "
            )
        budget = {"initial": float(str(hours or 0).replace(",", ".")), "sessions": {}}
    prev = sum(v["charged_hours"] for v in budget["sessions"].values())
    allowed = min(float(options.get("session_hours", 12)), budget["initial"] - prev)
    if not summary_only and (
        not 0 < budget["initial"] <= 40 or not 0.05 <= allowed <= 12
    ):
        raise RuntimeError("Kalan süre yetersiz veya bütçe geçersiz. Oturumu kapat.")
    print("Kart", gpu, "Bu oturumun çalışma sınırı (saat)", round(allowed, 3))
    if (
        not summary_only
        and input(
            "Drive kaydı, GPU kullanımı ve bitince çalışma zamanının silinmesi için EVET yaz: "
        ).strip()
        != "EVET"
    ):
        print("Başlatılmadı. Kullanılmayan çalışma zamanını kapat.")
        return
    started = time.time()
    end = started + (allowed * 3600 if not summary_only else 900)
    sess = dict(start=started, gpu=gpu, charged_hours=0.0)
    if not summary_only:
        budget["sessions"][tag] = sess
        save(base / "hours.json", budget)

    def archive():
        j = Journal(out, run)
        save(out / "journal_summary.json", j.summary())
        if (out / "status.json").exists():
            from state import progress

            progress(j, read(out / "status.json"))
            put(base / f"DURUM{suffix}.txt", (out / "DURUM.txt").read_bytes())
        if continuation and (base / "YEREL-C1.txt").is_file():
            put(out / "YEREL-C1.txt", (base / "YEREL-C1.txt").read_bytes())
        extras = [
            p
            for p in out.iterdir()
            if p.suffix in (".json", ".html", ".txt") and p.name != "running.json"
        ]
        j.snapshot(base / f"SONUC{suffix}.zip", extras)

    last_line = None

    class Critical(Exception):
        pass

    def execute(cmd, env, limit=None):
        nonlocal last_line
        pulse()
        deadline = min(end, time.time() + limit) if limit else end
        if deadline - time.time() < 15:
            raise TimeoutError("Oturum sınırı")
        with (work / "child.log").open("w") as log:
            proc = subprocess.Popen(
                cmd,
                cwd=work,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while proc.poll() is None:
                    if time.time() >= deadline:
                        raise TimeoutError("Süre doldu")
                    try:
                        proc.wait(timeout=min(25, max(1, deadline - time.time())))
                    except subprocess.TimeoutExpired:
                        pulse()
                        if (out / "status.json").exists():
                            status = read(out / "status.json")
                            current = (
                                cmd[-1],
                                sum(status["remaining"].values()),
                                len(status["failed"]),
                            )
                            if current != last_line:
                                print(
                                    current[0],
                                    "· Kalan",
                                    current[1],
                                    "· Hata",
                                    current[2],
                                    flush=True,
                                )
                                last_line = current
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=12)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        pass
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            log.flush()
            child = redact((work / "child.log").read_text(errors="replace"), env)
            with (out / "progress.log").open("a", encoding="utf8") as stream:
                stream.write(child)
            if proc.returncode:
                if proc.returncode in (74, 78) or any(
                    t in child
                    for t in (
                        "No space left on device",
                        "Disk quota exceeded",
                        "Input/output error",
                        "Transport endpoint is not connected",
                    )
                ):
                    raise Critical("Disk veya ayar kilidi hatası")
                raise RuntimeError(f"İşlem hatası {proc.returncode} · progress.log")

    ready = False
    try:
        pulse()
        j = Journal(out, run)
        last = base / f"SONUC{suffix}.zip"
        if not last.exists() or not zipfile.is_zipfile(last):
            last = base / f"SONUC{suffix}.previous.zip"
        for path in [package, base / f"GERI-YUKLE{suffix}.zip", last]:
            if not path.exists():
                continue
            if path.name == f"SONUC{suffix}.zip" and not zipfile.is_zipfile(path):
                print("Bozuk yedek. Drive kayıtları kullanılacak.")
                continue
            with zipfile.ZipFile(path) as z:
                if "progress/version.json" not in z.namelist():
                    continue
                if json.loads(z.read("progress/version.json"))["run"] != run:
                    if path.name == f"GERI-YUKLE{suffix}.zip":
                        raise ValueError("Sürüm uyuşmazlığı")
                    continue
                j.restore(z)
                if (
                    "progress/UMIT-100.json" in z.namelist()
                    and not (out / "UMIT-100.json").exists()
                ):
                    put(out / "UMIT-100.json", z.read("progress/UMIT-100.json"))
        if not continuation and (base / "UMIT-100.json").is_file():
            put(out / "UMIT-100.json", (base / "UMIT-100.json").read_bytes())
        if continuation:
            from state import inherit

            inherit(j, work / "seed.json")
            from state import migrate_all

            migrate_all(j, base)
            print("İndeks C1 · Cevap C1 · Hakem C1 · RRF 30")
        ready = True
        pulse()
        print("Doğrulanan kayıt:", len(j.data), "bozuk/yetersiz satır:", j.bad)
        env = dict(
            os.environ,
            DBTR_ROOT=str(out),
            DBTR_RUN=run,
            DBTR_GPU=gpu,
            PYTHONPATH=str(work),
            PYTHONUNBUFFERED="1",
            TOKENIZERS_PARALLELISM="false",
            OPENBLAS_NUM_THREADS="1",
        )
        for name in [
            "GEMINI_API_KEY",
            "COLIVARA_API_KEY",
            "QDRANT_URL",
            "QDRANT_API_KEY",
            "OPENSEARCH_URL",
        ]:
            env.pop(name, None)
        clean_env = env.copy()
        active = enabled(options.get("services", [])) if not summary_only else set()
        if active:
            from google.colab import userdata

            for service in active:
                for name in REMOTE[service]:
                    try:
                        value = userdata.get(name).strip()
                        if value:
                            env[name] = value
                    except Exception:
                        print(name, "bekleniyor")
        for name in ("QDRANT_URL", "OPENSEARCH_URL"):
            if name in env and not env[name].startswith("https://"):
                env.pop(name)
                print(name, "HTTPS adresi gerekli")
        if env.get("QDRANT_URL") and not env.get("QDRANT_API_KEY"):
            env.pop("QDRANT_URL")
            print("Qdrant Cloud için QDRANT_API_KEY eksik")
        if not summary_only:
            visual = [
                s
                for s, key in (("20", "COLIVARA_API_KEY"), ("21", "GEMINI_API_KEY"))
                if env.get(key)
            ]
            j.once("lock/human_external", lambda: visual)
        rate = options.get("credits_per_hour")
        if rate is not None:
            sess["rate"] = float(rate)

        def pip(packages, target=None):
            cmd = [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--disable-pip-version-check",
            ]
            if target:
                cmd += ["--target", str(target), "--no-deps"]
            execute(cmd + packages, clean_env, 1800)

        def report():
            execute([sys.executable, "reporting.py"], clean_env, 600)
            archive()

        if summary_only:
            execute([sys.executable, "reporting.py"], clean_env, 600)
            return
        errors = {}
        installed = set()

        def scoped(names):
            stage_env = clean_env.copy()
            stage_env["DBTR_SYSTEMS"] = " ".join(names)
            stage_env["DBTR_ENABLED"] = " ".join(sorted(active))
            stage_env["CONTROL_RUN_LOG"] = str(control)
            for system in active.intersection(names):
                for name in REMOTE[system]:
                    if env.get(name):
                        stage_env[name] = env[name]
            return stage_env

        def prepare(phase, stage_env):
            if phase in ("base", "axes", "ocr", "visual"):
                deps = work / "deps"
                if "deps" not in installed:
                    pip(
                        [
                            "transformers==4.56.2",
                            "huggingface-hub==0.36.2",
                            "tokenizers==0.22.1",
                            "safetensors>=0.4.3",
                            "snowballstemmer==3.0.1",
                        ],
                        deps,
                    )
                    installed.add("deps")
                stage_env["PYTHONPATH"] = str(work) + os.pathsep + str(deps)
            if phase == "axes" and phase not in installed:
                try:
                    pip(["qdrant-client>=1.12,<2", "opensearch-py>=2,<4"])
                except Exception as err:
                    errors["stores"] = str(err)
            if phase in ("qwen", "answers", "judge") and "vllm" not in installed:
                pip(["vllm==0.35.0", "snowballstemmer==3.0.1"])
                installed.add("vllm")
            if phase == "visual" and "19" in stage_env["DBTR_SYSTEMS"].split():
                # Keep the visual stack isolated from the torch version required by vLLM.
                if "colqwen" not in installed:
                    execute(
                        [
                            sys.executable,
                            "-m",
                            "pip",
                            "install",
                            "-q",
                            "--target",
                            str(work / "colqwen"),
                            "colpali-engine==0.3.13",
                            "peft==0.17.1",
                            "transformers==4.56.2",
                            "torch==2.7.1",
                            "torchvision==0.22.1",
                            "einops",
                            "accelerate==1.10.1",
                            "pymupdf",
                            "numpy<2.3",
                        ],
                        clean_env,
                        1800,
                    )
                    installed.add("colqwen")
                stage_env["PYTHONPATH"] = str(work) + os.pathsep + str(work / "colqwen")
            elif phase == "visual" and "21" in stage_env["DBTR_SYSTEMS"].split():
                pip(["pymupdf"])
            if phase == "ocr":
                stage_env["FLAGS_use_mkldnn"] = "0"
                execute(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "--target",
                        str(work / "paddle"),
                        "pymupdf",
                        "paddlepaddle",
                        "paddleocr>=3,<4",
                    ],
                    clean_env,
                    1800,
                )
                stage_env["PYTHONPATH"] += os.pathsep + str(work / "paddle")
            if phase in ("qwen", "answers") and "40GB" in gpu:
                stage_env["DBTR_DEVICE"] = "cpu"
            installed.add(phase)

        control = base / "YEREL-C1.txt"
        log(control, "OTURUM", run[:16])
        waiting = read(out / "pending.json") if (out / "pending.json").exists() else {}
        for name, keys in REMOTE.items():
            if name not in active or not all(env.get(k) for k in keys):
                waiting[name] = (
                    "Kapalı" if name not in active else "Erişim bilgisi eksik"
                )
                log(control, "BEKLİYOR", name, waiting[name])
        save(out / "pending.json", waiting)
        for phase, names in PLAN:
            if end - time.time() < 90:
                break
            names = [
                s
                for s in names
                if s not in REMOTE
                or (s in active and all(env.get(k) for k in REMOTE[s]))
            ]
            if not names and phase not in ("answers", "judge"):
                continue
            stage_env = scoped(names)
            label = phase + " " + " ".join(names)
            try:
                save(work / "needed.json", False)
                execute([sys.executable, "engine.py", "check", phase], stage_env)
                if not read(work / "needed.json"):
                    continue
                log(control, "BAŞLADI", label)
                prepare(phase, stage_env)
                execute([sys.executable, "engine.py", phase], stage_env)
                errors.pop(label, None)
                log(control, "BİTTİ", label)
            except Exception as exc:
                if fatal(exc) or isinstance(exc, Critical):
                    raise
                private_error(label, exc, root=out, log=work / "vllm.log")
                errors[label] = diagnostic(exc)
                log(control, "BEKLİYOR", label, errors[label])
            save(out / "stages.json", errors)
            if end - time.time() > 100:
                archive()
        if end - time.time() > 75:
            try:
                report()
            except Exception as exc:
                if fatal(exc) or isinstance(exc, Critical):
                    raise
                private_error("report", exc, root=out, log=work / "vllm.log")
                log(control, "HATA", "report", diagnostic(exc))
    except KeyboardInterrupt:
        print("Durduruldu. Kapanış kaydı hazırlanıyor.", flush=True)
    finally:
        try:
            if not summary_only:
                meter(sess, allowed, time.time())
                sess["ended"] = time.time()
                save(base / "hours.json", budget)
                save(out / "usage.json", budget)
            if ready:
                archive()
            if lock.exists() and read(lock)["tag"] == tag:
                save(lock, dict(tag=tag, updated=0))
            if ready:
                print(f"Drive / DocBenchTR-TAM / SONUC{suffix}.zip")
        finally:
            if not summary_only:
                try:
                    drive.flush_and_unmount()
                finally:
                    runtime.unassign()


if __name__ == "__main__":
    run_colab(globals()["paket"], globals().get("ayar", {}))
