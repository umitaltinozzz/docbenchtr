import os
import random
import statistics
import collections
import itertools
from pathlib import Path
from state import read, enc, save, put, sha, Journal
from engine import Flow, ARMS, SYSTEMS, EXTRA, ONLINE, summarize, verdict, human_systems
from docbenchtr.v1.evaluate.answers import answer_metrics


def agreement(pairs):
    if not pairs:
        return None
    actual = statistics.mean(abs(a - b) for a, b in pairs)
    expected = statistics.mean(
        abs(a - b) for (a, _), (_, b) in itertools.product(pairs, repeat=2)
    )
    return 1 - actual / expected if expected else None


def human(f):
    j = f.j
    systems = human_systems(j)
    missing = {
        s: sum(f"judge/{s}/{k}" not in j.data for k in f.ids["test"]) for s in systems
    }
    if any(missing.values()):
        return dict(
            status="waiting_for_judges",
            remaining={s: n for s, n in missing.items() if n},
        )

    def draw():
        rng = random.Random(20261217)
        candidates = {}
        for k in f.ids["test"]:
            ready = [
                s
                for s in systems
                if verdict(j.data.get(f"answer/{s}/{k}"))
                and verdict(j.data.get(f"judge/{s}/{k}"))
            ]
            if len(ready) >= 2:
                candidates[k] = ready
        if len(candidates) < 50:
            return []
        keys = rng.sample(sorted(candidates), 50)
        return [[k, s] for k in keys for s in rng.sample(candidates[k], 2)]

    sample = j.data.get("human/sample", {}).get("value") or draw()
    if not sample:
        return "50 soruda ikişer yanıt ve hakem sonucu bekleniyor"
    j.once("human/sample", lambda: sample)
    cards = []
    ratings = {}
    for k, s in sample:
        code = sha(enc([j.run, k, s]))[:16]
        row = j.data[f"answer/{s}/{k}"]
        ratings[code] = j.data[f"judge/{s}/{k}"]["grade"]
        cards.append(
            dict(
                id=code,
                q=f.requests[k].query,
                reference=f.gold[k]["reference_answer"],
                answer=row["text"],
                claims=f.gold[k]["required_claims"],
                evidence=f.evidence(s, k)[1],
            )
        )
    key = sha(enc([c["id"] for c in cards]))
    html = (
        Path("human.html")
        .read_text("utf8")
        .replace(
            "/*CARDS*/",
            enc(dict(cards=cards, key=key)).decode().replace("<", "\\u003c"),
        )
    )
    put(j.root / "UMIT-100.html", html.encode())
    path = j.root / "UMIT-100.json"
    if path.exists():
        data = read(path)
        actual = data.get("ratings", {})
        if (
            data.get("key") != key
            or set(actual) != set(ratings)
            or any(type(x) is not int or x not in (0, 1, 2) for x in actual.values())
        ):
            return "İnsan kararları farklı örnekleme ait veya eksik"
        pairs = [(v, ratings[k]) for k, v in actual.items()]
        result = dict(
            n=len(pairs),
            linear_weighted_kappa=agreement(pairs),
            exact=sum(a == b for a, b in pairs) / len(pairs),
            source_sha256=sha(path.read_bytes()),
        )
        saved = j.once("human/agreement", lambda: result)
        if saved != result:
            return "İnsan karar dosyası kilitten sonra değişti"
    return j.data.get("human/agreement", {}).get(
        "value", "Ümit değerlendirmesi bekleniyor"
    )


def report(f):
    j = f.j
    metrics = {}
    stability = {}
    answers = {}
    coverage = {}
    scores_by_question = {}
    outcomes = {}
    for s in SYSTEMS + EXTRA:
        phase = "axis" if s in EXTRA else "main"
        scores = []
        counts = collections.Counter()
        scores_by_question[s] = {}
        for k in f.ids["test"]:
            row = j.data.get(f"{phase}/{s}/{k}")
            counts[row["status"] if row else "missing"] += 1
            if row:
                sc = f.score(k, row)
                if sc is not None:
                    scores.append(sc)
                    scores_by_question[s][k] = sc["recall@5"]
        coverage[s] = dict(
            expected=len(f.ids["test"]),
            scored=len(scores),
            missing=counts["missing"],
            failed=counts["failed"],
            overflow=counts["overflow"],
            done=counts["done"],
        )
        if scores:
            metrics[s] = dict(
                n=len(scores),
                **{m: statistics.mean(x[m] for x in scores) for m in scores[0]},
            )
    for s in ONLINE:
        pairs = []
        for k in f.ids["stable"]:
            rows = [j.data.get(f"{p}/{s}/{k}") for p in ["main", "rep1", "rep2"]]
            if all(map(verdict, rows)):
                pairs.extend([(rows[0]["pages"], r["pages"]) for r in rows[1:]])
        if pairs:
            stability[s] = dict(
                n=len(pairs),
                incomplete_triples=len(f.ids["stable"]) - len(pairs) // 2,
                same=statistics.mean(a == b for a, b in pairs),
                jaccard5=statistics.mean(
                    len(set(a[:5]) & set(b[:5])) / max(1, len(set(a[:5] + b[:5])))
                    for a, b in pairs
                ),
            )
    for s in ARMS + ["compress"]:
        items = []
        outcomes[s] = {}
        invalid = 0
        grounded = []
        for k in f.ids["test"]:
            a, b = (
                ("compression", "compressed_judge")
                if s == "compress"
                else ("answer", "judge")
            )
            row = j.data.get(f"{b}/{s}/{k}")
            if not row or row["status"] == "overflow":
                continue
            ans = j.data[f"{a}/{s}/{k}"]
            invalid += int(bool(ans.get("invalid_citations")))
            if verdict(row):
                grounded.append(row["grounded"])
            items.append(
                dict(
                    question_id=k,
                    answerable=f.gold[k]["answerable"],
                    technical_error=not verdict(row),
                    verdict="abstain"
                    if row.get("refusal")
                    else ["wrong", "partial", "correct"][row.get("grade", 0)],
                )
            )
            outcomes[s][k] = dict(items[-1], faithfulness=row.get("faithfulness"))
        if items:
            answers[s] = dict(
                answer_metrics(items),
                recorded=len(items),
                expected=len(f.ids["test"]),
                faithfulness_counts=dict(
                    collections.Counter(
                        r["faithfulness"]
                        for r in outcomes[s].values()
                        if not r["technical_error"]
                    )
                ),
                unprovided_page_citation_count=invalid,
                grounded_rate=statistics.mean(grounded) if grounded else None,
            )
    accounting = collections.defaultdict(list)
    for key, row in j.data.items():
        phase = key.split("/")[0]
        if phase in ("lock", "model", "human"):
            continue
        accounting[phase].append(row)
    costs = {}
    for phase, rows in accounting.items():
        times = sorted(
            r.get(
                "seconds",
                r.get("value", {}).get("seconds", 0)
                if isinstance(r.get("value"), dict)
                else 0,
            )
            for r in rows
        )
        usage = collections.Counter()
        for r in rows:
            if "usage" in r:
                usage.update(r["usage"])
            elif isinstance(r.get("value"), dict):
                usage.update(r["value"].get("usage", {}))
        costs[phase] = dict(
            n=len(rows),
            seconds=sum(times),
            median_s=statistics.median(times),
            p95_s=times[int((len(times) - 1) * 0.95)],
            usage=dict(usage),
        )
    result = dict(
        coverage=coverage,
        retrieval=metrics,
        stability=stability,
        answers=answers,
        accounting=costs,
        graph_pages=read(j.root / "graph-pages.json")
        if (j.root / "graph-pages.json").exists()
        else {},
        human=human(f),
        note="Only recorded rows. Stage times overlap index construction. Billing requires actual session usage.",
    )
    save(
        j.root / "question_scores.json",
        dict(
            scores=scores_by_question,
            answer_outcomes=outcomes,
        ),
    )
    save(j.root / "metrics.json", result)
    return summarize(j)


if __name__ == "__main__":
    j = Journal(os.environ["DBTR_ROOT"], os.environ["DBTR_RUN"])
    print(report(Flow(j))["remaining"])
