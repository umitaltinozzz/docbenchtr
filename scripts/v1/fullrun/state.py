"""Immutable first outcomes, integrity checked per job. No executable checkpoints."""

import errno
import hashlib
import json
import time
import os
import uuid
import zipfile
import re
from pathlib import Path
from collections import Counter, defaultdict


def sha(b):
    return hashlib.sha256(b).hexdigest()


def enc(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def read(p):
    return json.loads(Path(p).read_bytes())


def put(p, b):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + ".part-" + uuid.uuid4().hex)
    q.write_bytes(b)
    replace_file(q, p)


def replace_file(source, target):
    for delay in (0.1, 0.3, 1, 2, None):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)


def save(p, x):
    put(p, enc(x))


class Wait(Exception):
    pass


class Limit(BaseException):
    pass


FAITHFULNESS = ("supported", "partially_supported", "unsupported")


def validate(k, v):
    if not isinstance(k, str) or not isinstance(v, dict):
        return False
    if v.get("status") == "failed":
        return bool(v.get("error"))
    if v.get("status") == "overflow":
        return k.split("/")[1:2] == ["18"]
    if v.get("status") != "done":
        return False
    if k.startswith(("main/", "dev/", "rep", "axis/", "grid/")):
        p = v.get("pages")
        return (
            isinstance(p, list)
            and len(set(p)) == len(p) <= 10
            and all(type(i) is int and i > 0 for i in p)
        )
    if k.startswith(("answer/", "compression/")):
        return bool(v.get("text", "").strip())
    if k.startswith(("judge/", "compressed_judge/")):
        return (
            type(v.get("grade")) is int
            and v["grade"] in (0, 1, 2)
            and type(v.get("refusal")) is bool
            and v.get("faithfulness") in FAITHFULNESS
            and v.get("grounded") is (v["faithfulness"] == "supported")
        )
    return "value" in v


def progress(j, info):
    labels = dict(
        grid="Ayar seçimi",
        dev="Geliştirme",
        main="Ana",
        rep1="Tekrar 1",
        rep2="Tekrar 2",
        axis="Ek deneyler",
        answer="Cevap",
        judge="Hakem",
        compression="Sıkıştırma",
        compressed_judge="Sıkıştırma hakemi",
    )
    info.update(j.summary())
    info["remaining"] = {
        name: n - sum(j.counts[name].values()) for name, n in info["targets"].items()
    }
    info["failed"] = [k for k, v in j.data.items() if v["status"] == "failed"]
    info["execution_finished"] = not any(info["remaining"].values())
    info["human_pending"] = "human/agreement" not in j.data
    info["completed"] = (
        info["execution_finished"] and not info["failed"] and not info["human_pending"]
    )
    expected = info["human_systems"]
    remaining_judges = info["test_count"] * len(expected) - sum(
        n.startswith("judge/") and n.split("/")[1] in expected for n in j.data
    )
    info["human_judges_remaining"] = remaining_judges
    if info["completed"]:
        action = "Sonuç ZIP’ini indir."
    elif info["human_pending"] and (j.root / "UMIT-100.html").exists():
        action = "UMIT-100.html hazır. Kararlarını kaydet ve CPU rapor modunu çalıştır."
    elif remaining_judges > 0:
        action = f"Form için {remaining_judges} hakem kaydı bekleniyor. Oturum kesilirse aynı hücreyi çalıştır."
    else:
        action = "Aşağıdaki eksikleri ve metrics.json dosyasını kontrol et."
    lines = [
        "DocBenchTR v0.6   " + j.run[:16],
        action,
        "Hedefler kapalı dış servisleri de içerir. Eksik kayıtlar başarı sayılmaz.",
        "Aşama | Başarı | Hata | Bağlama sığmadı | Kalan | Hedef",
    ]
    for stage, n in info["targets"].items():
        c = j.counts[stage]
        lines.append(
            " | ".join(
                map(
                    str,
                    [
                        labels[stage],
                        c["done"],
                        c["failed"],
                        c["overflow"],
                        info["remaining"][stage],
                        n,
                    ],
                )
            )
        )
    lines.append(
        "Ayarlar " + ("kilitli" if "lock/settings" in j.data else "bekleniyor")
    )
    lines.append(
        "ÜMİT · "
        + (
            "değerlendirme kaydedildi"
            if not info["human_pending"]
            else "UMIT-100.html hazır"
            if (j.root / "UMIT-100.html").exists()
            else "anonim form henüz hazır değil"
        )
    )
    for f in ["pending.json", "stages.json"]:
        if (j.root / f).exists():
            for k, v in read(j.root / f).items():
                lines.append(f"Bekliyor · {k} · {v}")
    if (j.root / "graph-pages.json").exists():
        info["graph_pages"] = read(j.root / "graph-pages.json")
        for system, stats in info["graph_pages"].items():
            lines.append(
                f"Grafik {system} · işlenemeyen sayfa {stats['failed']}/{stats['pages']}"
            )
    save(j.root / "status.json", info)
    put(j.root / "DURUM.txt", ("\n".join(lines) + "\n").encode("utf8"))
    return info


def inherit(j, path):
    parent = read(path)
    rows = parent["rows"]
    settings = rows["lock/settings"]["value"]
    if settings["run"] != parent["run"] or settings["answer_concurrency"] != 1:
        raise ValueError("Parent lock")
    settings.update(
        run=j.run,
        source_run=parent["run"],
        source_zip=parent["source"],
        judge_version=2,
        index_concurrency=1,
        judge_concurrency=1,
    )
    batch = bytearray()
    for k, v in rows.items():
        if k.startswith(("judge/", "compressed_judge/", "human/")):
            raise ValueError(k)
        if k in j.data:
            if enc(j.data[k]) != enc(v):
                raise ValueError("Parent conflict " + k)
            continue
        j.add(k, v, persist=False)
        raw = enc([j.run, k, v])
        batch.extend(sha(raw).encode() + b" " + raw + b"\n")
    if batch:
        put(j.root / ("work-" + uuid.uuid4().hex + ".jsonl"), batch)


PREVIOUS = "81e76a820f319401b79724f21e9a359592c34e510653d0d6b03b45f47da1a27e"


FOURTH = "7e2c76e8f322654630619c0339c9e5d0fd835f716feb9012caa855bf0a309999"


YEREL_C4 = "ee7854c0866c7abce360cd66fc5edd95553a5abce9d54d3b1e7c0416a90dbe46"
SOURCES = {
    PREVIOUS: ("DEVAM", "migration/session3"),
    FOURTH: ("A1004", "migration/session4"),
    "3cea02e5679a9cde96dd11a955645300efc4e6e9f6bdfb0cd0b238192241b427": (
        "KONTROL",
        "migration/control",
    ),
    "e1ce3958057f21f988d92f603f1c4058d7c393af2cf8d09125e05ca71c71002a": (
        "TEKRAR",
        "migration/retry",
    ),
    YEREL_C4: ("YEREL", "migration/yerel"),
}


def migrate_all(j, base):
    from operations import require_lock

    require_lock(j)
    for source, (suffix, marker) in SOURCES.items():
        if (base / source[:16]).is_dir() or any(
            (base / f"SONUC-{suffix}{ext}").exists()
            for ext in (".zip", ".previous.zip")
        ):
            import_previous(j, base, source)
    if not any(marker in j.data for _, marker in SOURCES.values()):
        raise ValueError("Önceki Drive kayıtları veya SONUC-DEVAM.zip bulunamadı")


def import_previous(j, base, source=PREVIOUS):
    """Only read the previous run. Checkpoint live and archived work together."""
    suffix, marker = SOURCES[source]
    if marker in j.data:
        return
    folder = base / source[:16]
    if folder.is_dir():
        old = Journal(folder, source)
    else:
        old = Journal(j.root / "previous-empty", source)
    seen_archive = False
    for name in (f"SONUC-{suffix}.zip", f"SONUC-{suffix}.previous.zip"):
        path = base / name
        if not path.is_file():
            continue
        try:
            with zipfile.ZipFile(path) as z:
                if json.loads(z.read("progress/version.json"))["run"] != source:
                    continue
                seen_archive = True
                for member in z.namelist():
                    if re.fullmatch(r"progress/work-[a-f0-9]{32}\.jsonl", member):
                        with z.open(member) as stream:
                            old.load(stream)
        except (zipfile.BadZipFile, KeyError, json.JSONDecodeError):
            print("Yedek okunamadı", name)
    if not old.data:
        if seen_archive or any(
            (base / f"SONUC-{suffix}{ext}").is_file()
            for ext in (".zip", ".previous.zip")
        ):
            raise ValueError("Kayıt devralınamadı " + suffix)
        return
    if "lock/settings" in old.data:
        from operations import require_lock

        require_lock(old, legacy=True)
    if old.bad:
        print("Üçüncü oturumda doğrulanamayan satır", old.bad)
    batch = bytearray()
    count = 0
    excluded = 0
    for k, v in old.data.items():
        # Only YEREL used parallel indexing. Never relabel those outputs as C1.
        if source == YEREL_C4 and (
            k.startswith("index/")
            or k.partition("/")[2].partition("/")[0] in {"7", "10", "13", "14"}
        ):
            excluded += 1
            continue
        if k.startswith(("lock/", "human/", "migration/")):
            continue
        if k in j.data:
            if enc(j.data[k]) != enc(v):
                raise ValueError("Conflicting source " + k)
            continue
        if (
            k.startswith(("judge/", "compressed_judge/"))
            and v.get("judge_version") != 2
        ):
            continue
        j.add(k, v, False)
        raw = enc([j.run, k, v])
        batch.extend(sha(raw).encode() + b" " + raw + b"\n")
        count += 1
    if batch:
        put(j.root / ("work-" + uuid.uuid4().hex + ".jsonl"), batch)
    j.once(marker, lambda: dict(run=source, added=count, excluded_c4=excluded))
    if excluded:
        print("C1 için ayrılan eski indeks ve bağımlı kayıtlar", excluded)
    print(marker, "ek kayıt", count)


class Journal:
    def __init__(self, root, run):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.run = run
        self.data = {}
        self.bad = 0
        self.counts = defaultdict(Counter)
        self.session = uuid.uuid4().hex
        self.written = 0
        self.log = self.root / ("work-" + self.session + ".jsonl")
        for p in sorted(self.root.glob("work-*.jsonl")):
            with p.open("rb") as f:
                self.load(f)

    def load(self, lines, restore=False):
        for line in lines:
            try:
                digest, raw = line.rstrip(b"\r\n").split(b" ", 1)
                if sha(raw).encode() != digest:
                    raise ValueError
                run, k, v = json.loads(raw)
                if run != self.run or not validate(k, v):
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError):
                self.bad += 1
                continue
            if k in self.data:
                if enc(self.data[k]) != enc(v):
                    raise ValueError("Conflicting checkpoint: " + k)
                continue
            self.add(k, v, restore)

    def add(self, k, v, persist=True):
        if k in self.data or not validate(k, v):
            raise ValueError("Unexpected result " + k)
        if persist:
            if self.written and self.written % 256 == 0:
                self.log = self.root / ("work-" + uuid.uuid4().hex + ".jsonl")
            self.written += 1
            raw = enc([self.run, k, v])
            with self.log.open("ab") as f:
                f.write(sha(raw).encode() + b" " + raw + b"\n")
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError as e:
                    if e.errno not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):
                        raise
        self.data[k] = v
        self.counts[k.split("/")[0]][v["status"]] += 1

    def once(self, k, fn):
        if k not in self.data:
            start = time.monotonic()
            self.add(
                k, dict(status="done", value=fn(), seconds=time.monotonic() - start)
            )
        return self.data[k]["value"]

    def restore(self, z):
        for name in z.namelist():
            if re.fullmatch(r"progress/work-[a-f0-9]{32}\.jsonl", name):
                with z.open(name) as stream:
                    self.load(stream, True)

    def summary(self):
        return dict(
            run=self.run,
            records=len(self.data),
            invalid_lines=self.bad,
            counts=dict(self.counts),
        )

    def snapshot(self, target, extras=()):
        tmp = target.with_suffix(".part")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            z.writestr("progress/version.json", enc({"run": self.run}))
            for f in [*sorted(self.root.glob("work-*.jsonl")), *extras]:
                if f.is_file():
                    z.write(f, "progress/" + f.name)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip():
                raise IOError("Snapshot CRC")
        for pause in (0.15, 0.5, 1, 2, None):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:
                if pause is None:
                    if not target.exists():
                        raise
                    previous = target.with_suffix(".previous.zip")
                    os.replace(target, previous)
                    try:
                        os.replace(tmp, target)
                    except OSError:
                        os.replace(previous, target)
                        raise
                    break
                time.sleep(pause)
