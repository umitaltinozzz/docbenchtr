"""Contextual kosusu: modal run --detach modal_contextual.py --saat 1.9   (ayni komut kaldigi yerden surer)"""
import modal
from pathlib import Path
HERE = Path(__file__).resolve().parent
app = modal.App("docbenchtr-contextual"); vol = modal.Volume.from_name("docbenchtr", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("vllm==0.35.0", "snowballstemmer==3.0.1").env({"HF_HOME": "/v/hf", "PYTHONIOENCODING": "utf-8"})
    .add_local_file(HERE.parent / "DocBenchTR-DEVAM.zip", "/root/DocBenchTR-DEVAM.zip")
    .add_local_file(HERE / "ctx_yonet.py", "/root/ctx/ctx_yonet.py").add_local_file(HERE.parent / "pageindex/pi_yonet.py", "/root/ctx/pi_yonet.py")
)


# timeout ucret siniridir: en cok 2 saat, yaklasik 5,3 $.
@app.function(image=image, gpu="A100-40GB", cpu=4, memory=32768, volumes={"/v": vol}, timeout=2 * 3600, retries=0, max_containers=1)
def contextual(saat, asamalar):
    import subprocess, sys
    code = subprocess.call([sys.executable, "/root/ctx/ctx_yonet.py", "--paket", "/root/DocBenchTR-DEVAM.zip", "--cikti", "/v/contextual", "--saat", str(saat), "--asamalar", asamalar])
    vol.commit(); return code


@app.local_entrypoint()
def main(saat: float = 1.9, asamalar: str = "ozet,arama,cevap,hakem"):
    if not 0 < saat <= 1.9: raise SystemExit("--saat sinir disinda")
    print("Cikis kodu:", contextual.remote(saat, asamalar))
