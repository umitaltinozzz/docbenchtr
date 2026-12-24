"""SDK'nin LLM'siz adimlarini PDF ozetiyle eslesen onbellekten verir; eslesme yoksa asil islev calisir."""
import copy, functools, hashlib, json, zipfile
from pathlib import Path
Z = Path(__file__).with_name("onbellek.zip")
@functools.lru_cache(2)
def al(p):
    with zipfile.ZipFile(Z) as z:
        n = hashlib.sha256(Path(p).read_bytes()).hexdigest() + ".json"
        return json.loads(z.read(n)) if n in z.namelist() else None
def kur():
    import pageindex.flash.api as api
    from pageindex.local_api import LocalAPI
    toc, metin = api.extract_toc, LocalAPI._extract_page_texts
    def t(p, workers=None, use_embedded_toc=True):
        r = al(str(p)) if isinstance(p, (str, Path)) and use_embedded_toc else None
        return copy.deepcopy(r["toc"]) if r else toc(p, workers=workers, use_embedded_toc=use_embedded_toc)
    def m(p):
        r = al(str(p)); return list(r["metin"]) if r else metin(p)
    api.extract_toc = t; LocalAPI._extract_page_texts = staticmethod(m)
