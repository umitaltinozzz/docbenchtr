"""RAPTOR (sistem 10) kosusu: ozet agaci (16 paralel) -> arama -> cevap (C1) -> hakem (C1).
Ana kod degismez. Farklar PROTOKOL-RAPTOR.md icinde. Ayni komut kaldigi yerden surer."""
import argparse, collections, contextlib, json, os, shutil, subprocess, sys, threading, time, types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; S = "10"; ES = 16; ASAMA = ["ozet", "arama", "cevap", "hakem"]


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
    """Ozet agacini yazar. Istem, sinirlar (768, sonra 1536), dortlu gruplama ve anahtar ana kodla ayni.
    Katmanlar siralidir, katman ici ve belgeler paraleldir. Iki sinirda da kesilen dugum bos kalir."""
    engine, j, flow = ac(); import models
    from state import enc, sha, read
    from operations import private_error
    from docbenchtr.v1.chunking.structure import ChunkUnit
    from docbenchtr.v1.systems.tree import build_raptor_tree
    kilit = threading.Lock(); say = collections.Counter(); dur = threading.Event(); t0 = time.time(); suren = {}
    from retrieval import Index
    from docbenchtr.v1.embed.e5 import E5Tokenizer
    idx = object.__new__(Index); idx.tk = E5Tokenizer()  # yalniz pencereleme: ana kod agaci pencerelenmis parcalardan kurar
    birim = {d: list(idx.window([ChunkUnit(**r) for r in read("chunks/" + m["code"] + ".json")])) for d, m in flow.sources.items()}; toplam = 0
    for u in birim.values():
        n = len(u)
        while n > 1: n = -(-n // 4); toplam += n
    print("OZET toplam", toplam, flush=True)

    def bir(doc, p):
        k = "index/" + sha(enc([p, 256]))
        with kilit:
            if k in j.data: say["hazir"] += 1; return j.data[k]["value"]["text"]
            bekle = suren.get(k); benim = bekle is None
            if benim: bekle = suren[k] = threading.Event()
        if not benim:  # ayni istem baska yerde yaziliyor
            bekle.wait()
            if k not in j.data: raise RuntimeError("es istem yazilamadi")
            return j.data[k]["value"]["text"]
        try:
            if dur.is_set(): raise RuntimeError("durduruldu")
            cli = models.Chat(models.QWEN); cli.reset(False); neden = None; b = time.monotonic(); deger = None
            for limit in (768, 1536):
                cli.last_raw = None
                try: deger = dict(text=cli.ask(p, limit)); break
                except ValueError as e:
                    neden = str(e)[:120]
                    with kilit: private_error(k, e, cli.last_raw, j.root)
            if deger is None: deger = dict(text="", error=neden, page=[doc, None])
            with kilit:
                j.add(k, dict(status="done", value=dict(deger, usage=dict(cli.usage)), seconds=time.monotonic() - b, concurrency=ES)); say["tamam" if deger["text"] else "bos"] += 1
                n = say["tamam"] + say["bos"]
                if n % 250 == 0: print("OZET", n, "/", toplam, dict(say), round((time.time() - t0) / 60, 1), "dk", flush=True)
            return deger["text"]
        except BaseException as e:  # sunucu hatasi: kayda gecmez, kosu durur, sonra surer
            if not dur.is_set(): dur.set(); print("OZET HATA", doc, type(e).__name__, str(e)[:300], "| neden", repr(e.__cause__)[:200], flush=True)
            raise
        finally: bekle.set()

    def agac(doc):
        def katman(gruplar): return list(havuz.map(lambda g: bir(doc, "Ortak konuları ve sayıları koruyarak kısaca özetle:\n" + "\n".join(g)), gruplar))
        return len(build_raptor_tree(birim[doc], lambda g: katman([g])[0], summarize_batch=katman)["nodes"])
    real = subprocess
    def popen(a, **k): a = list(a); a[a.index("--max-num-seqs") + 1] = str(ES); return real.Popen(a, **k)
    models.subprocess = types.SimpleNamespace(check_output=real.check_output, STDOUT=real.STDOUT, TimeoutExpired=real.TimeoutExpired, Popen=popen)
    with models.server(j):
        print("OZET sunucu hazir", flush=True); t0 = time.time()
        with ThreadPoolExecutor(ES) as havuz, ThreadPoolExecutor(len(birim)) as belgeler: dugum = sum(belgeler.map(agac, birim))
    print("OZET BITTI", dict(say), "dugum", dugum, round((time.time() - t0) / 60, 1), "dk", flush=True)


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
    import retrieval; hazirla = retrieval.Document.prepare
    def prepare(self, s):
        yeni = s == S and s not in self.special; hazirla(self, s)
        if yeni:  # bos kalan dugum aramaya girmez
            puan = self.special[s].score_fn; self.special[s].score_fn = lambda q, t: puan(q, t) if t.strip() else -1.0
    retrieval.Document.prepare = prepare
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
        sira = [x for x in ASAMA if x in ph]; hak = 2
        while sira:
            s = sira[0]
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
            if code and s == "ozet" and hak: hak -= 1; print("OZET durdu, kaldigi yerden yeniden", flush=True); continue
            sira.pop(0)
            if code: raise RuntimeError(f"{s} kod {code}: " + (out / "ayrinti.log").read_text(encoding="utf8", errors="replace")[-1800:])
    except (TimeoutError, RuntimeError) as e: hata = str(e); print("DURDU", e, flush=True)
    from state import Journal
    j = Journal(root, run); c = collections.Counter((k.split("/")[0], v["status"]) for k, v in j.data.items() if k.split("/")[1:2] == [S])
    bos = [v["value"]["page"] for k, v in j.data.items() if k.startswith("index/") and v["value"].get("error") and "page" in v["value"]]
    print("SONUC bozuk", j.bad, {"/".join(k): v for k, v in sorted(c.items())}, "bos dugum", bos, "| hata:", "var" if hata else "yok", flush=True)
    return 1 if hata else 0


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1].startswith("_"): globals()[sys.argv[1][1:]]()
    else: sys.exit(main())
