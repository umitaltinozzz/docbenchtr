"""Gemini cevap ve hakem: modal run --detach modal_gemini.py --saat 1.0   (ayni komut kaldigi yerden surer)"""
import modal
from pathlib import Path
HERE = Path(__file__).resolve().parent
app = modal.App("docbenchtr-gemini"); vol = modal.Volume.from_name("docbenchtr", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("vllm==0.35.0", "snowballstemmer==3.0.1").env({"HF_HOME": "/v/hf", "PYTHONIOENCODING": "utf-8"})
    .add_local_file(HERE.parent / "DocBenchTR-DEVAM.zip", "/root/DocBenchTR-DEVAM.zip")
    .add_local_file(HERE / "gem_yonet.py", "/root/ctx/gem_yonet.py").add_local_file(HERE / "gemini_arama.json", "/root/ctx/gemini_arama.json").add_local_file(HERE.parent / "pageindex/pi_yonet.py", "/root/ctx/pi_yonet.py")
)


# timeout ucret siniridir: en cok 65 dakika, yaklasik 2,9 $.
@app.function(image=image, gpu="A100-40GB", cpu=4, memory=32768, volumes={"/v": vol}, timeout=65 * 60, retries=0, max_containers=1)
def gemini(saat, asamalar):
    import subprocess, sys
    code = subprocess.call([sys.executable, "/root/ctx/gem_yonet.py", "--paket", "/root/DocBenchTR-DEVAM.zip", "--cikti", "/v/gemini", "--saat", str(saat), "--asamalar", asamalar])
    vol.commit(); return code


@app.local_entrypoint()
def main(saat: float = 1.0, asamalar: str = "cevap,hakem"):
    if not 0 < saat <= 1.0: raise SystemExit("--saat sinir disinda")
    print("Cikis kodu:", gemini.remote(saat, asamalar))
