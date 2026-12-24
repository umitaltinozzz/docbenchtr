import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import pi_onbellek; pi_onbellek.kur()
from pageindex.flash.api import page_index_flash
s = Path(sys.argv[1]); ok = 0; t = time.time()
for p in sorted((s / "pdf").glob("*.pdf")):
    a = page_index_flash(str(p), summary=False, optimize="merge")["structure"]; b = json.loads((s / f"agac-{p.stem}.json").read_text(encoding="utf8"))
    ok += a == b; print("" if a == b else "FARK " + p.stem, end="")
print("ayni agac", ok, "/ 20", round(time.time() - t, 1), "sn")
