"""Gemini Embedding 2 (sistem 21): cevap (C1) -> hakem (C1). Aramalar yerelde bitti (gemini_yerel.py), gemini_arama.json ile gelir.
Ana kod degismez. Ayni komut kaldigi yerden surer."""
import argparse, collections, contextlib, json, os, shutil, subprocess, sys, threading, time, types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; S = "21"; ASAMA = ["cevap", "hakem"]


def ac():
    """Alt surec: gunlugu ve ana motoru yalniz sistem 21 icin acar."""
    import engine
    from state import Journal
    from operations import require_lock
    engine.REMOTE = {}  # aramalar hazir, dis servis yok: hatalar diger sistemlerle ayni kurala tabi
    engine.ARMS = [S]; chain = engine.Flow.chain
    engine.Flow.chain = lambda self, judge=False: (x for x in chain(self, judge) if x[0].split("/")[1] == S)
    j = Journal(os.environ["DBTR_ROOT"], os.environ["DBTR_RUN"]); require_lock(j); assert not j.bad
    return engine, j, engine.Flow(j)


def cevap():
    engine, j, flow = ac()
    if next(flow.chain(False), None): flow.process("answers")
    print("CEVAP BITTI", flush=True)


def hakem():
    ac(); import devam
    devam.judge(False); devam.judge(True); print("HAKEM BITTI", flush=True)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--paket", required=True); a.add_argument("--cikti", required=True); a.add_argument("--saat", type=float, required=True); a.add_argument("--asamalar", default=",".join(ASAMA))
    o = a.parse_args(); ph = o.asamalar.split(","); end = time.time() + o.saat * 3600
    if set(ph) - set(ASAMA): raise SystemExit("Bilinmeyen asama")
    from pi_yonet import unpack, start, stop
    work, run = unpack(o.paket); out = Path(o.cikti).resolve(); out.mkdir(parents=True, exist_ok=True); sys.path.insert(0, str(work)); os.chdir(work)
    import devam
    root = out / ("gunluk-" + run[:16]); j, _ = devam.seed(root, run); assert not j.bad
    from state import enc
    for k, v in json.loads((HERE / "gemini_arama.json").read_text(encoding="utf8")).items():
        if k in j.data: assert enc(j.data[k]) == enc(v), k
        else: j.add(k, v)
    assert sum(k.startswith("main/21/") and v["status"] == "done" for k, v in j.data.items()) == 675
    if not (root / "judge_pending.json").exists(): (root / "judge_pending.json").write_text("{}")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True).splitlines()[0].rsplit(",", 1)[0].strip()
    base = os.environ.get("PYTHONPATH", "")
    env = dict(os.environ, DBTR_ROOT=str(root), DBTR_RUN=run, DBTR_GPU=gpu, DBTR_SYSTEMS="", DBTR_ENABLED="", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false", PYTHONPATH=os.pathsep.join([str(work), str(HERE), *([base] if base else [])]))
    print("Kart", gpu, "surum", run[:16], "kayit", len(j.data), flush=True); hata = None
    try:
        for s in [x for x in ASAMA if x in ph]:
            print("BASLADI", s, flush=True)
            with open(out / "ayrinti.log", "ab") as log:
                p = start([sys.executable, str(Path(__file__).resolve()), "_" + s], env=env, cwd=work, stdout=subprocess.PIPE, stderr=log)
                def pump(p=p, log=log):
                    for l in p.stdout:
                        log.write(l); log.flush()
                        if l.startswith((b"OZET", b"ARAMA", b"CEVAP", b"HAKEM", b"Hakem", b"dev ", b"main ")): print(l.decode(errors="replace").rstrip(), flush=True)
                t = threading.Thread(target=pump, daemon=True); t.start()
                try: code = p.wait(timeout=max(1, end - time.time()))
                except subprocess.TimeoutExpired: raise TimeoutError("Sure doldu") from None
                finally: stop(p); t.join(10)
            if code: raise RuntimeError(f"{s} kod {code}: " + (out / "ayrinti.log").read_text(encoding="utf8", errors="replace")[-1800:])
    except (TimeoutError, RuntimeError) as e: hata = str(e); print("DURDU", e, flush=True)
    from state import Journal
    j = Journal(root, run); c = collections.Counter((k.split("/")[0], v["status"]) for k, v in j.data.items() if k.split("/")[1:2] == [S])
    print("SONUC bozuk", j.bad, {"/".join(k): v for k, v in sorted(c.items())}, "| hata:", "var" if hata else "yok", flush=True)
    return 1 if hata else 0


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1].startswith("_"): globals()[sys.argv[1][1:]]()
    else: sys.exit(main())
