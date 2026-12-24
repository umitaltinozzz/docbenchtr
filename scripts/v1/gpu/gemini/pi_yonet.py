"""Gercek PageIndex kosusu: indeks -> agac (P11) -> ajan (P12) -> cevap -> hakem.
Ana paketi acar; ana kod degismez. Yeni kayitlar P11/P12 kimligiyle ayri klasore yazilir."""
import argparse, collections, contextlib, hashlib, json, os, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.request, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; NEW = ["P11", "P12"]; KIND = {"P11": "agac", "P12": "ajan"}
STAGES = ["indeks", "agac", "ajan", "cevap", "hakem"]
YAVAS = ["S02", "SCAN2_M_ITU_TEZI"]  # standard mod: istekler tek tek gider, digerleriyle ayni anda yurur


def devral(src, out, run, j, haric):
    """Onceki kosunun butun P11/P12 kayitlarini devralir; haric belgeler yeniden yapilir. Kaynak klasor degismez."""
    from state import Journal
    kod = {}
    for n in ("agac", "ajan"):
        rows = [json.loads(l) for l in (src / (n + ".jsonl")).read_bytes().splitlines()]; kod.update({r["id"]: r["belge"] for r in rows})
        if not (out / (n + ".jsonl")).exists():
            t = out / (n + ".part"); t.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["belge"] not in haric), encoding="utf8"); os.replace(t, out / (n + ".jsonl"))
    if not (out / "depo").exists(): shutil.copytree(src / "depo", out / "depo")
    (out / "indeks").mkdir(exist_ok=True)
    for p in (src / "indeks").glob("*.json"):
        if p.stem not in haric and not (out / "indeks" / p.name).exists(): shutil.copyfile(p, out / "indeks" / p.name)
    n = 0
    for k, v in Journal(src / ("gunluk-" + run[:16]), run).data.items():
        q = k.split("/")
        if q[1:2] and q[1] in NEW and kod[q[2]] not in haric and k not in j.data: j.add(k, v); n += 1
    print("Devralinan", n, "yeniden yapilacak belge", haric, flush=True)


def tohumla(src, out, run, j):
    """Pilotun indekslerini ve P12 kayitlarini aynen devralir. Pilotun P11 kayitlari alinmaz, yerinde kalir."""
    from state import Journal
    if not (out / "indeks").exists():
        for n in ("depo", "indeks"): shutil.copytree(src / n, out / n)
        shutil.copyfile(src / "ajan.jsonl", out / "ajan.jsonl")
    n = 0
    for k, v in Journal(src / ("gunluk-" + run[:16]), run).data.items():
        if k.split("/")[1:2] == ["P12"] and k not in j.data: j.add(k, v); n += 1
    print("Pilottan devralinan", n, flush=True)


def unpack(pkg):
    w = Path(tempfile.mkdtemp(prefix="dbtr_pi_")).resolve()
    with zipfile.ZipFile(pkg) as z:
        man = z.read("checksums.json")
        for n, d in json.loads(man).items():
            raw = z.read(n); t = (w / n).resolve()
            if not t.is_relative_to(w) or hashlib.sha256(raw).hexdigest() != d: raise SystemExit("Bozuk paket: " + n)
            t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(raw)
    return w, hashlib.sha256(man).hexdigest()


def start(cmd, **k): return subprocess.Popen(cmd, start_new_session=True, **k)


def stop(p):
    if p.poll() is not None and os.name == "nt": return
    if os.name == "nt": subprocess.call(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); p.wait(); return
    for s, w in ((signal.SIGTERM, 15), (signal.SIGKILL, 0)):
        try: os.killpg(p.pid, s)
        except ProcessLookupError: break
        t = time.time()
        while time.time() - t < w and p.poll() is None: time.sleep(.3)
    p.wait()


@contextlib.contextmanager
def vllm(log, end):
    from models import QWEN, REV
    cmd = ["vllm", "serve", QWEN, "--host", "127.0.0.1", "--port", "8497", "--dtype", "bfloat16", "--max-model-len", "131072", "--max-num-seqs", "16",
           "--gpu-memory-utilization", "0.88", "--seed", "20261217", "--revision", REV, "--tokenizer-revision", REV, "--enable-prefix-caching",
           "--default-chat-template-kwargs", '{"enable_thinking":false}', "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
           "--structured-outputs-config", '{"backend":"xgrammar","disable_any_whitespace":true}',
           "--generation-config", "vllm", "--override-generation-config", '{"temperature":0,"max_new_tokens":32768}']
    with open(log, "ab") as f:
        p = start(cmd, stdout=f, stderr=subprocess.STDOUT)
        try:
            while True:
                if p.poll() is not None: raise RuntimeError("vLLM kapandi: " + Path(log).read_text(errors="replace")[-1500:])
                if time.time() > end: raise TimeoutError("Sure doldu")
                try: urllib.request.urlopen("http://127.0.0.1:8497/v1/models", timeout=3).close(); break
                except OSError: time.sleep(3)
            print("Model sunucusu hazir", flush=True); yield
        finally: stop(p)


def transfer(j, out):
    """Istemcinin satirlarini P11/P12 kayitlari olarak gunluge ekler."""
    n = 0
    for s, kind, stage in [(s, k, r) for r in ("main", "rep1", "rep2") for s, k in KIND.items()]:
        p = out / (kind + ("" if stage == "main" else "-" + stage) + ".jsonl")
        if not p.exists(): continue
        for l in p.read_bytes().splitlines():
            r = json.loads(l); key = f"{stage}/{s}/{r['id']}"
            if key in j.data: continue
            if r["status"] == "done": row = dict(status="done", pages=r["pages"])
            else: row = dict(status="failed", error=r["error"])
            j.add(key, dict(row, seconds=r["seconds"], gpu=os.environ["DBTR_GPU"], **({"usage": r["usage"]} if "usage" in r else {}))); n += 1
    return n


def child(mode):
    """cevap / hakem alt sureci: ana motor yalniz P11 ve P12 icin calisir."""
    import engine, devam
    engine.ARMS = NEW; chain = engine.Flow.chain
    engine.Flow.chain = lambda self, judge=False: (x for x in chain(self, judge) if x[0].split("/")[1] in NEW)
    if mode == "_cevap":
        from state import Journal
        from operations import require_lock
        j = Journal(os.environ["DBTR_ROOT"], os.environ["DBTR_RUN"]); require_lock(j); flow = engine.Flow(j)
        if next(flow.chain(False), None): flow.process("answers")
    else: devam.judge(False); devam.judge(True)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--paket", required=True); a.add_argument("--cikti", required=True); a.add_argument("--istemci", default=sys.executable)
    a.add_argument("--saat", type=float, default=1.0); a.add_argument("--asamalar", default=",".join(STAGES)); a.add_argument("--belgeler", default=""); a.add_argument("--soru", type=int, default=0); a.add_argument("--tohum"); a.add_argument("--devral"); a.add_argument("--haric", default=""); a.add_argument("--ajan-hepsi", action="store_true"); a.add_argument("--tekrar", action="store_true")
    o = a.parse_args(); ph = o.asamalar.split(","); end = time.time() + o.saat * 3600
    if set(ph) - set(STAGES): raise SystemExit("Bilinmeyen asama")
    if o.tekrar and (not o.devral or set(ph) - {"agac", "ajan"}): raise SystemExit("--tekrar yalniz --devral ile ve agac,ajan asamalariyla")
    work, run = unpack(o.paket); out = Path(o.cikti).resolve(); out.mkdir(parents=True, exist_ok=True); sys.path.insert(0, str(work)); os.chdir(work)
    import devam
    root = out / ("gunluk-" + run[:16]); j, _ = devam.seed(root, run); assert not j.bad
    if o.devral: devral(Path(o.devral), out, run, j, [d for d in o.haric.split(",") if d])
    if o.tohum: tohumla(Path(o.tohum), out, run, j)
    if not (root / "judge_pending.json").exists(): (root / "judge_pending.json").write_text("{}")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True).splitlines()[0].rsplit(",", 1)[0].strip()
    env = dict(os.environ, DBTR_ROOT=str(root), DBTR_RUN=run, DBTR_GPU=gpu, DBTR_SYSTEMS="", DBTR_ENABLED="", PI_WORK=str(work), PI_OUT=str(out), PI_BELGELER=o.belgeler,
               PI_SORU=str(o.soru), PI_AJAN="test" if o.ajan_hepsi else "stable", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1", OPENAI_AGENTS_DISABLE_TRACING="1", LITELLM_LOCAL_MODEL_COST_MAP="True")
    os.environ["DBTR_GPU"] = gpu; print("Kart", gpu, "surum", run[:16], "devralinan", len(j.data), flush=True)

    def execute(cmd, extra, belgeler=None, tekrar=""):
        base = os.environ.get("PYTHONPATH", ""); e = dict(env, PYTHONPATH=os.pathsep.join([*map(str, extra), *([base] if base else [])]))
        e["PI_TEKRAR"] = tekrar
        if belgeler is not None: e["PI_BELGELER"] = ",".join(belgeler)
        with open(out / "ayrinti.log", "ab") as log:
            p = start(cmd, env=e, cwd=work, stdout=subprocess.PIPE, stderr=log)
            def pump():
                for l in p.stdout:
                    log.write(l); log.flush()
                    if l.startswith((b"INDEKS", b"AGAC", b"AJAN", b"ATLANDI", b"Hakem")): print(l.decode(errors="replace").rstrip(), flush=True)
            t = threading.Thread(target=pump, daemon=True); t.start()
            try: code = p.wait(timeout=max(1, end - time.time()))
            except subprocess.TimeoutExpired: raise TimeoutError("Sure doldu") from None
            finally: stop(p); t.join(10)
        if code: raise RuntimeError(f"kod {code}: " + (out / "ayrinti.log").read_text(encoding="utf8", errors="replace")[-1500:])

    bad = []
    try:
        first = [p for p in STAGES[:3] if p in ph]
        if o.tekrar:
            with vllm(out / "vllm.log", end):
                for r in ("rep1", "rep2"):
                    for s in first: print("BASLADI", r, s, flush=True); execute([o.istemci, str(HERE / "pi_istemci.py"), s], [HERE], None, r)
        elif first:
            with vllm(out / "vllm.log", end):
                istemci = lambda s, b=None: execute([o.istemci, str(HERE / "pi_istemci.py"), s], [HERE], b)
                secili = [d for d in o.belgeler.split(",") if d] or sorted(m["code"] for m in json.loads((work / "inputs/sources.json").read_bytes()).values())
                yavas = [d for d in YAVAS if d in secili and not (out / "indeks" / (d + ".json")).exists()] if "indeks" in first else []
                hizli = [d for d in secili if d not in yavas]; hata = []
                def arka(d):
                    try: istemci("indeks", [d])
                    except Exception as e: hata.append(e)
                ts = [threading.Thread(target=arka, args=(d,)) for d in yavas]
                for t in ts: t.start()
                try:
                    for s in first:
                        print("BASLADI", s, flush=True)
                        if hizli: istemci(s, hizli)
                finally:
                    for t in ts: t.join()
                if hata: raise hata[0]
                for s in first[1:] if first[0] == "indeks" and yavas else []: print("BASLADI", s, "yavas belgeler", flush=True); istemci(s, yavas)
        print("Aktarilan", transfer(j, out), flush=True)
        for s in ph:
            if s in STAGES[3:]: print("BASLADI", s, flush=True); execute([sys.executable, str(HERE / "pi_yonet.py"), "_" + s], [work, HERE])
    except (TimeoutError, RuntimeError) as e: bad.append(str(e)); print("DURDU", e, flush=True)
    from state import Journal
    j = Journal(root, run); c = collections.Counter((k.split("/")[0], k.split("/")[1], v["status"]) for k, v in j.data.items() if k.split("/")[1:2] and k.split("/")[1] in NEW)
    print("SONUC bozuk", j.bad, {"/".join(k): v for k, v in sorted(c.items())}, "takilan hakem", len(json.loads((root / "judge_pending.json").read_text(encoding="utf8"))), "| hata:", "var" if bad else "yok", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:] in (["_cevap"], ["_hakem"]): child(sys.argv[1])
    else: sys.exit(main())
