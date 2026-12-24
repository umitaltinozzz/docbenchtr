"""Compare independent index builds. Query terms are held fixed."""

from pathlib import Path
import time
import os
import statistics
from state import Journal, read, save, put, sha, enc
from retrieval import Document, Index, RetrievalRequest, TERMS
from models import Chat, server, QWEN, REV
from docbenchtr.v1.chunking.structure import ChunkUnit
from docbenchtr.v1.evaluate.evidence import score_evidence
from operations import private_error

SYSTEMS = {"7": "Contextual", "13": "GraphRAG", "14": "LightRAG", "10": "RAPTOR"}
ARMS = ("C1", "C4", "C1b")


class PilotChat(Chat):
    def __init__(self, arm, terms):
        super().__init__(QWEN)
        self.width = 4 if arm == "C4" else 1
        self.terms = terms
        self.outputs = []
        self.seconds = 0

    def obj(self, prompt, n=512, schema=None):
        if schema != TERMS:
            return super().obj(prompt, n, schema)
        if prompt not in self.terms:
            self.terms[prompt] = super().obj(prompt, n, schema)
        return self.terms[prompt]

    def batch(self, j, prompts, n, **opts):
        t = time.perf_counter()
        rows = super().batch(j, prompts, n, **opts)
        self.seconds += time.perf_counter() - t
        self.outputs.extend(
            sha(enc(r.get("text", r.get("graph")))) if "error" not in r else None
            for r in rows
        )
        return rows


def measure(idx, data, s, arm, terms):
    chat = PilotChat(arm, terms)
    pages = {int(i): v for i, v in data["pages"].items()}
    d = Document(
        idx, data["doc"], pages, [ChunkUnit(**u) for u in data["units"]], 30, chat=chat
    )
    d.prepare(s)
    result = {}
    for k, q in data["queries"].items():
        chat.reset()
        item = d.run(s, RetrievalRequest(**q))
        if item.status != "completed":
            raise ValueError(item.status)
        ranking = item.final_ranked_pages[:5]
        if len(set(ranking)) != len(ranking) or not set(ranking) <= set(pages):
            raise ValueError("ranking")
        gold = data["targets"][k]
        score = score_evidence(ranking, gold)["recall@5"] if gold is not None else None
        result[k] = {"top5": ranking, "recall": score}
    return dict(hashes=chat.outputs, seconds=chat.seconds, queries=result)


def compare(a, b):
    left, right = a["hashes"], b["hashes"]
    if (
        len(left) != len(right)
        or not left
        or a["queries"].keys() != b["queries"].keys()
    ):
        raise ValueError("unmatched")
    bad = sum(x is None or y is None for x, y in zip(left, right))
    diff = sum(x != y and x is not None and y is not None for x, y in zip(left, right))
    pairs = [(x, b["queries"][k]) for k, x in a["queries"].items()]
    return dict(
        changed=diff,
        invalid=bad,
        total=len(left),
        queries=len(pairs),
        rank=sum(x["top5"] != y["top5"] for x, y in pairs),
        sets=sum(set(x["top5"]) != set(y["top5"]) for x, y in pairs),
        empty=sum(not x["top5"] or not y["top5"] for x, y in pairs),
        scores=[
            (x["recall"], y["recall"]) for x, y in pairs if x["recall"] is not None
        ],
    )


def report(rows, codes):
    lines = [
        "DocBenchTR · İndeks pilotu · Geliştirme kümesi",
        "C1b bağımsız C1 tekrarı. Farklar C1'e göre sayılır.",
        "Sistem       Kol   Çıktı farkı  Bozuk  İlk 5 sıra  Küme  Boş*  Recall@5 C1 / kol   Süre C1 / kol",
    ]
    for s, label in SYSTEMS.items():
        for arm in ("C1b", "C4"):
            try:
                pairs = [(rows[c][s]["C1"], rows[c][s][arm]) for c in codes]
                stats = [compare(x, y) for x, y in pairs]

                def total(field):
                    return sum(row[field] for row in stats)

                scores = [pair for row in stats for pair in row["scores"]]
                recalls = (
                    " / ".join(f"{statistics.mean(v):.3f}" for v in zip(*scores))
                    if scores
                    else "—"
                )
                times = (
                    "paylaşımlı"
                    if s == "14"
                    else " / ".join(
                        f"{sum(i['seconds'] for i in side):.1f}s"
                        for side in zip(*pairs)
                    )
                )
                lines.append(
                    f"{label:<12} {arm:<4} {total('changed'):4}/{total('total'):<5} {total('invalid'):>5} {total('rank'):>7}/{total('queries'):<2} {total('sets'):>5} {total('empty'):>4}    {recalls:<17}  {times}"
                )
            except (KeyError, ValueError):
                lines.append(f"{label:<12} {arm:<4} EKSİK · karşılaştırma yapılamadı")
    lines.extend(
        [
            "",
            "* En az bir kolun boş sıralama verdiği çiftler. Bozuk indeks girdileri çıktı farkından ayrı.",
            "Süre yalnız indeks model çağrıları ve yerel kayıt işlemleridir. GraphRAG ve LightRAG aynı çıkarımı paylaşır.",
            "Recall@5 yalnız cevaplanabilir geliştirme soruları içindir. Bu pilot cevap doğruluğunu ölçmez.",
            "Küçük örneklem eşdeğerliği kanıtlamaz. Ana deneyin ayarları değiştirilmedi.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(idx, docs, out, work):
    terms = {}
    rows = {}
    steps = len(docs) * len(ARMS) * len(SYSTEMS)
    count = 0
    errors = 0
    for pos, data in enumerate(docs):
        code = data["code"]
        rows[code] = {s: {} for s in SYSTEMS}
        for arm in ARMS if pos == 0 else ("C4", "C1", "C1b"):
            # A fresh index journal for every arm, no cross-arm replay.
            idx.j = Journal(work / code / arm, code + arm)
            for s, label in SYSTEMS.items():
                count += 1
                title = f"{count}/{steps} · {code} · {arm} · {label}"
                print(title, flush=True)
                put(out / "DURUM.txt", title.encode())
                try:
                    item = measure(idx, data, s, arm, terms)
                except Exception as exc:
                    private_error(title, exc, root=out)
                    item = {"error": type(exc).__name__}
                if "error" in item or None in item.get("hashes", []):
                    errors += 1
                rows[code][s][arm] = item
                save(
                    out / "OLCUM.json",
                    dict(model=QWEN, revision=REV, rows=rows, errors=errors),
                )
                put(out / "RAPOR.txt", report(rows, [d["code"] for d in docs]).encode())
    put(out / "DURUM.txt", f"24/24 bitti · Hatalı veya eksik ölçüm {errors}".encode())


if __name__ == "__main__":
    out = Path(os.environ["PILOT_DIR"])
    work = Path("trial")
    j = Journal(work / "root", "pilot")
    try:
        idx = Index(j)
        with server(j) as chat:
            chat.reset(False)
            chat.ask("Yalnızca TAMAM yaz.", 64)
            run(idx, read("dev.json"), out, work)
    except Exception as exc:
        private_error("pilot", exc, root=out)
        raise
