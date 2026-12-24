"""LLM'siz ve yavas SDK adimlarini (extract_toc, PyPDF2 metni) onceden hesaplanmis olarak onbellek.zip'e koyar.
Kullanim: onbellek_uret.py <iskelet ve pdf klasoru>. Cikti SDK 0.4.0'in kendi ciktisidir."""
import hashlib, json, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
def one(p):
    from pageindex.local_api import LocalAPI
    return p.stem, hashlib.sha256(p.read_bytes()).hexdigest(), LocalAPI._extract_page_texts(str(p))
if __name__ == "__main__":
    s = Path(sys.argv[1]); pdfs = sorted((s / "pdf").glob("*.pdf")); assert len(pdfs) == 20
    man = json.loads(zipfile.ZipFile(Path(__file__).resolve().parents[1] / "DocBenchTR-DEVAM.zip").read("checksums.json"))
    with ProcessPoolExecutor(5) as ex, zipfile.ZipFile(Path(__file__).with_name("onbellek.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for n, sha, texts in ex.map(one, pdfs):
            assert man[f"pdf/{n}.pdf"] == sha, n
            z.writestr(sha + ".json", json.dumps(dict(kod=n, toc=json.loads((s / f"iskelet-{n}.pdf.json").read_text(encoding="utf8")), metin=texts), ensure_ascii=False))
            print(n, len(texts), flush=True)
