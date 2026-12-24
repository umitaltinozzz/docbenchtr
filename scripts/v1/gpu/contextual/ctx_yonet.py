"""Contextual (sistem 7) kosusu: ozet (16 paralel) -> arama -> cevap (C1) -> hakem (C1).
Ana kod degismez. Farklar PROTOKOL-CONTEXTUAL.md icinde. Ayni komut kaldigi yerden surer."""
import argparse, collections, contextlib, json, os, shutil, subprocess, sys, threading, time, types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; S = "7"; ES = 16; ASAMA = ["ozet", "arama", "cevap", "hakem"]


def ac():
    """Alt surec: gunlugu ve ana motoru yalniz sistem 7 icin acar."""
    import engine
    from state import Journal
    from operations import require_lock
    engine.ARMS = [S]; chain = engine.Flow.chain
    engine.Flow.chain = lambda self, judge=False: (x for x in chain(self, judge) if x[0].split("/")[1] == S)
    j = Journal(os.environ["DBTR_ROOT"], os.environ["DBTR_RUN"]); require_lock(j); assert not j.bad
    return engine, j, engine.Flow(j)


def ozet():
    """Eksik sayfa baglamlarini yazar. Istem, sinirlar (768, sonra 1536) ve anahtar ana kodla ayni. Iki sinirda da kesilen sayfa bos baglam alir."""
    engine, j, flow = ac(); import models
    from state import enc, sha, Wait
    from retrieval import excerpt
    from operations import private_error
    isler = {}
    for doc, pages in flow.docs.items():
        for n, t in pages.items():
            if not t.strip(): continue
            p = "Bu belge sayfasının aranması için 40 kelimelik bağlam oluştur. Önceki, ilgili ve sonraki sayfalar:\n" + excerpt(pages, [x for x in (n - 1, n, n + 1) if x in pages], 2000)
            k = "index/" + sha(enc([p, 128]))
            if k not in j.data: isler.setdefault(k, (p, doc, n))
    toplam = len(isler); print("OZET kalan", toplam, flush=True)
    if not isler: return
    kilit = threading.Lock(); say = collections.Counter(); t0 = time.time(); dur = threading.Event()

    def bir(is_):
        k, (p, doc, n) = is_
        if dur.is_set(): return
        cli = models.Chat(models.QWEN); cli.reset(False); neden = None; b = time.monotonic(); deger = None
        try:
            for limit in (768, 1536):
                cli.last_raw = None
                try: deger = dict(text=cli.ask(p, limit)); break
                except ValueError as e:
                    neden = str(e)[:120]
                    with kilit: private_error(k, e, cli.last_raw, j.root)
        except BaseException: dur.set(); raise  # sunucu hatasi: kayda gecmez, kosu durur, sonra surer
        if deger is None: deger = dict(text="", error=neden, page=[doc, n])
        with kilit:
            j.add(k, dict(status="done", value=dict(deger, usage=dict(cli.usage)), seconds=time.monotonic() - b, concurrency=ES)); say["bos" if not deger["text"] else "tamam"] += 1
            if sum(say.values()) % 250 == 0: print("OZET", sum(say.values()), "/", toplam, dict(say), round((time.time() - t0) / 60, 1), "dk", flush=True)
    real = subprocess
    def popen(a, **k): a = list(a); a[a.index("--max-num-seqs") + 1] = str(ES); return real.Popen(a, **k)
    models.subprocess = types.SimpleNamespace(check_output=real.check_output, STDOUT=real.STDOUT, TimeoutExpired=real.TimeoutExpired, Popen=popen)
    with models.server(j):
        print("OZET sunucu hazir", flush=True); t0 = time.time()
        with ThreadPoolExecutor(ES) as h: list(h.map(bir, isler.items()))
    print("OZET BITTI", dict(say), round((time.time() - t0) / 60, 1), "dk", flush=True)


def arama():
    """Gelistirme ve test aramasi. Dil modeli gerekmez; eksik ozet varsa durur."""
    engine, j, flow = ac(); import models
    flow.chat = models.Chat(models.QWEN); batch = models.Chat.batch
    def kayitli(self, jj, prompts, n, **k):
        from state import enc, sha
        eksik = sum("index/" + sha(enc([p, n])) not in jj.data for p in prompts)
        if eksik: raise RuntimeError(f"eksik ozet {eksik}")
        return batch(self, jj, prompts, n, **k)
    models.Chat.batch = kayitli
    flow.method(S); print("ARAMA BITTI", flush=True)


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
    bos = [v["value"]["page"] for k, v in j.data.items() if k.startswith("index/") and v["value"].get("error") and "page" in v["value"]]
    print("SONUC bozuk", j.bad, {"/".join(k): v for k, v in sorted(c.items())}, "bos ozetli sayfa", bos, "| hata:", "var" if hata else "yok", flush=True)
    return 1 if hata else 0


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1].startswith("_"): globals()[sys.argv[1][1:]]()
    else: sys.exit(main())
