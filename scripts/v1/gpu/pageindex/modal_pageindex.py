"""Modal'da gercek PageIndex. Pilot: modal run --detach modal_pageindex.py --pilot-mu
Tam kosu: modal run --detach modal_pageindex.py --saat 5   (ayni komut kaldigi yerden surer)"""
import modal
from pathlib import Path

HERE = Path(__file__).resolve().parent
app = modal.App("docbenchtr-pageindex")
vol = modal.Volume.from_name("docbenchtr", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("vllm==0.35.0", "snowballstemmer==3.0.1")
    .run_commands("python -m venv /pi && /pi/bin/pip install -q pageindex==0.4.0 litellm==1.105.1 openai-agents==0.20.0")
    .env({"HF_HOME": "/v/hf", "PYTHONIOENCODING": "utf-8"})
    .add_local_file(HERE.parent / "DocBenchTR-DEVAM.zip", "/root/DocBenchTR-DEVAM.zip")
)
for n in ("pi_yonet.py", "pi_istemci.py", "pi_yardim.py", "pi_onbellek.py", "onbellek.zip"):
    image = image.add_local_file(HERE / n, "/root/pi/" + n)
AYAR = dict(image=image, gpu="A100-40GB", cpu=4, memory=32768, volumes={"/v": vol}, retries=0, max_containers=1)


def kos(saat, belgeler, soru, asamalar, cikti="/v/pageindex", *ek):
    import subprocess, sys
    code = subprocess.call([sys.executable, "/root/pi/pi_yonet.py", "--paket", "/root/DocBenchTR-DEVAM.zip", "--cikti", cikti, "--istemci", "/pi/bin/python",
                            "--saat", str(saat), "--belgeler", belgeler, "--soru", str(soru), "--asamalar", asamalar, *ek])
    vol.commit(); return code


# timeout kesin ucret siniridir: pilot en cok 1 saat, tam kosu en cok 5,3 saat.
@app.function(timeout=3600, **AYAR)
def pilot(saat, asamalar): return kos(saat, "H04_ALT_TBMM_ARCHIVE,S03", 8, asamalar)


@app.function(timeout=int(5.3 * 3600), **AYAR)
def tam(saat, asamalar): return kos(saat, "", 0, asamalar, "/v/pageindex2", "--tohum", "/v/pageindex")


@app.function(timeout=int(3.2 * 3600), **AYAR)
def ek(saat, asamalar): return kos(saat, "", 0, asamalar, "/v/pageindex3", "--devral", "/v/pageindex2", "--haric", "S02,SCAN2_M_ITU_TEZI", "--ajan-hepsi")


# 100 soruluk kararlilik tekrarlari: rep1 ve rep2, yalniz arama. En cok 1,1 saat.
@app.function(timeout=int(1.1 * 3600), **AYAR)
def tekrar(saat): return kos(saat, "", 0, "agac,ajan", "/v/pageindex_tekrar", "--devral", "/v/pageindex3", "--tekrar")


@app.local_entrypoint()
def main(pilot_mu: bool = False, ek_mi: bool = False, tekrar_mi: bool = False, saat: float = 0.85, asamalar: str = "indeks,agac,ajan,cevap,hakem"):
    if tekrar_mi:
        if not 0 < saat <= 1: raise SystemExit("--saat sinir disinda")
        print("Cikis kodu:", tekrar.remote(saat)); return
    if not 0 < saat <= (0.9 if pilot_mu else 3 if ek_mi else 5): raise SystemExit("--saat sinir disinda")
    print("Cikis kodu:", (pilot if pilot_mu else ek if ek_mi else tam).remote(saat, asamalar))
