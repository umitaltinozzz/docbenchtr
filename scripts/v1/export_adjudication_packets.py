"""Export anonymous adjudication packets for disagreements/flagged items.

Reads locked B/C records from an annotation pilot state; never calls a model and
never writes an adjudication decision. Identity mapping stays only in the
coordinator file; the packet prompt and the single adjudicator entry file contain
anonymized candidates ("Aday 1", "Aday 2") in the recorded presentation order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docbenchtr.v1.questions import annotation_pilot as ap

def _prompt_sha256(text: str) -> str:
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


ENTRY_FILENAME = "HAKEM-GIRISI.md"
ALL_PACKETS_FILENAME = "TUM-PAKETLER.md"
TEMPLATE_FILENAME = "adjudicator_decisions.template.json"

DECISION_OUTPUT_HELP = """Her paket için `adjudicator_decisions.json` dosyasına şu şemayla karar yaz:

```json
{
  "schema_version": "adjudication-decisions-v1",
  "adjudicator": "bagimsiz-hakem",
  "decisions": [
    {
      "packet_id": "adj_q...",
      "question_id": "q...",
      "decision": "accept|edit|reject",
      "rationale": "...",
      "preferred_side": "Aday 1|Aday 2|yeni",
      "final_question_type": "direct_fact|paraphrase|cross_section|distractor|unanswerable|table_visual",
      "final_answerable": true,
      "final_evidence_groups": [{"id": "A", "alternatives": [[1]]}],
      "final_required_claims": [{"group_id": "A", "text": "..."}],
      "final_reference_answer": "... veya null",
      "reject_code": null
    }
  ]
}
```

Kurallar:
- Yalnızca bu giriş dosyasındaki `packet_id` ve anonim `Aday 1`/`Aday 2` kayıtlarını kullan; anotatör kimliklerini, model adlarını, üretici önerisini veya B/C rollerini araştırma.
- Gerekli sayfaları görmek için `pages_json` yolundaki belge sayfalarını kullan (`document_id` eşlemesiyle); tam belge kapsamı korunur.
- Hakem kararı ilk tur B/C kayıtlarını değiştirmez; yalnız yeni bir hakem kaydı üretir. `human_audit` alanını sen doldurmuyorsun.
- Kararları koordinatöre `adjudicator_decisions.json` dosyası olarak ver; aktarım `scripts/v1/import_adjudication_decisions.py` ile yapılır.
"""


def build_entry_markdown(
    packets: list[dict[str, Any]],
    *,
    anon_dir: Path,
    pages_json: Path | None,
    presentation_for_hint: dict[str, list[str]] | None = None,
) -> str:
    """Build a single anonymized adjudicator entry file (no B/C/model identities)."""
    lines: list[str] = []
    lines.append("# DocBenchTR v1 — GPT pilot50 anonim hakem girişi")
    lines.append("")
    lines.append(f"**Üretim zamanı (UTC):** {datetime.now(timezone.utc).isoformat()} · **Paket sayısı:** {len(packets)}")
    lines.append("")
    lines.append("Bu dosya yalnız anonim uyuşmazlık/flag paketlerini listeler. Adaylar `Aday 1` ve `Aday 2` olarak sunulmuştur; anotatör, model, üretici ve B/C kimlikleri bu girişte ve paketlerde gizlenmiştir. Koordinatör eşlemesi `coordinator/` altındadır ve hakem incelemesine dahil değildir.")
    lines.append("")
    lines.append("## İnceleme yönergesi")
    lines.append("")
    lines.append("1. Her paket için `anon/<packet_id>.md` dosyasını oku; soruyu yalnız hedef belgenin sayfalarına göre değerlendir.")
    lines.append("2. Belge sayfaları: `" + (str(pages_json.resolve()) if pages_json else "pages_json verilmedi") + "` (`document_id` ile erişilir). Tam belge kapsamı vardır; eksik sayfa bildirilirse karar verme.")
    lines.append("3. Aday 1 ve Aday 2 kayıtları anonimleştirilmiştir; varsa `preferred_side` yalnız `Aday 1`, `Aday 2` veya `yeni` olabilir.")
    lines.append("4. Kararını `adjudicator_decisions.json` dosyasına yaz; şema aşağıdadır. Hakem kararı ilk tur kilitli B/C kayıtlarını değiştirmez.")
    lines.append("")
    lines.extend(DECISION_OUTPUT_HELP.splitlines())
    lines.append("")
    lines.append("## Paketler")
    lines.append("")
    lines.append("| packet_id | document_id | alan | soru | nedenler | bayraklar | anonim paket |")
    lines.append("|---|---|---|---|---|---|---|")
    for packet in packets:
        q = str(packet.get("question") or "").replace("|", "\\|").replace("\n", " ")
        if len(q) > 160:
            q = q[:157] + "..."
        lines.append(
            f"| `{packet['packet_id']}` | `{packet.get('document_id')}` | {packet.get('field') or ''} | {q} | "
            f"{', '.join(packet.get('adjudication_reasons') or [])} | {', '.join(packet.get('flags') or []) or '—'} | "
            f"[anon/{packet['packet_id']}.md](anon/{packet['packet_id']}.md) |"
        )
    lines.append("")
    if packets:
        lines.append("## Paket özetleri (anonim)")
        lines.append("")
        for packet in packets:
            lines.append(f"### {packet['packet_id']}")
            lines.append("")
            lines.append(f"- document_id: `{packet.get('document_id')}`")
            lines.append(f"- alan: `{packet.get('field')}`")
            lines.append(f"- nedenler: `{packet.get('adjudication_reasons')}` · bayraklar: `{packet.get('flags')}`")
            lines.append(f"- soru: {packet.get('question')}")
            lines.append(f"- anonim adaylar ve tam istem: [anon/{packet['packet_id']}.md](anon/{packet['packet_id']}.md)")
            lines.append("")
    lines.append(f"Toplu okunabilir tüm anonim istemler: [{ALL_PACKETS_FILENAME}]({ALL_PACKETS_FILENAME})")
    lines.append("")
    lines.append(f"Karar şablonu: [{TEMPLATE_FILENAME}]({TEMPLATE_FILENAME})")
    lines.append("")
    return "\n".join(lines) + "\n"


def build_decisions_template(packets: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": "adjudication-decisions-v1",
        "adjudicator": "",
        "decisions": [
            {
                "packet_id": packet["packet_id"],
                "question_id": packet["question_id"],
                "decision": "",
                "rationale": "",
                "preferred_side": None,
                "final_question_type": None,
                "final_answerable": None,
                "final_evidence_groups": None,
                "final_required_claims": None,
                "final_reference_answer": None,
                "reject_code": None,
            }
            for packet in packets
        ],
    }


def export_packets(
    state_path: Path,
    out_dir: Path,
    *,
    pages_json: Path | None = None,
    expected_count: int | None = None,
) -> dict[str, Any]:
    state = json.loads(state_path.read_text("utf-8"))
    config = state.get("config") or {}
    seed = int(config.get("seed", 0))
    packets: list[dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "anon").mkdir(exist_ok=True)
    (out_dir / "coordinator").mkdir(exist_ok=True)
    for qid in (state.get("batch") or {}).get("selected_ids", []):
        item = (state.get("items") or {}).get(qid)
        if not item:
            continue
        compare = item.get("compare") or {}
        if compare.get("status") != "completed" or not compare.get("requires_adjudication"):
            continue
        b_stage = item["annotations"]["B"]
        c_stage = item["annotations"]["C"]
        if not (b_stage.get("status") == "completed" and b_stage.get("locked")
                and c_stage.get("status") == "completed" and c_stage.get("locked")):
            continue
        order = ap.adjudication_presentation_order(qid, seed)
        by_role = {"B": b_stage["record"], "C": c_stage["record"]}
        prompt = ap.build_adjudication_prompt(
            question_text=item["question"],
            record_b=by_role[order[0]],
            record_c=by_role[order[1]],
            document_id=item["document_id"],
        )
        ap.validate_adjudication_prompt(
            prompt,
            records=[by_role["B"], by_role["C"]],
            config=ap.PilotConfig(seed=seed),
        )
        packet_id = f"adj_{qid}"
        prompt_hash = _prompt_sha256(prompt)
        with (out_dir / "anon" / f"{packet_id}.md").open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(prompt.rstrip("\n") + "\n")
        coordinator = {
            "packet_id": packet_id,
            "question_id": qid,
            "document_id": item["document_id"],
            "field": item.get("field"),
            "question": item["question"],
            "adjudication_reasons": compare.get("adjudication_reasons"),
            "flags": compare.get("flags"),
            "disagreements": compare.get("disagreements"),
            "presentation_order": order,
            "candidate_mapping": {"Aday 1": order[0], "Aday 2": order[1]},
            "prompt_sha256": prompt_hash,
            "pages_json": str(pages_json.resolve()) if pages_json else None,
            "human_audit": None,
        }
        (out_dir / "coordinator" / f"{packet_id}.json").write_text(
            json.dumps(coordinator, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        packets.append(coordinator)
    # Single entry file and concatenated prompts (anonymized only).
    all_prompts = []
    for packet in packets:
        prompt = (out_dir / "anon" / f"{packet['packet_id']}.md").read_text("utf-8").rstrip()
        all_prompts.append(f"## {packet['packet_id']}\n\n{prompt}\n")
    (out_dir / ALL_PACKETS_FILENAME).write_text("# Tüm anonim hakem paketleri\n\n" + "\n---\n\n".join(all_prompts), encoding="utf-8")
    entry = build_entry_markdown(packets, anon_dir=out_dir / "anon", pages_json=pages_json)
    (out_dir / ENTRY_FILENAME).write_text(entry, encoding="utf-8")
    (out_dir / TEMPLATE_FILENAME).write_text(
        json.dumps(build_decisions_template(packets), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "state_path": str(state_path),
        "out_dir": str(out_dir),
        "packet_count": len(packets),
        "entry_file": str(out_dir / ENTRY_FILENAME),
        "all_packets_file": str(out_dir / ALL_PACKETS_FILENAME),
        "template_file": str(out_dir / TEMPLATE_FILENAME),
        "packets": packets,
        "human_audit": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default=str(ROOT / "data" / "v1" / "annotation_pilot" / "gpt_pilot50_live" / "pilot_state.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "v1" / "annotation_pilot" / "gpt_pilot50_live" / "adjudication_packets"))
    parser.add_argument("--pages-json", default=str(ROOT / "data" / "v1" / "drafts" / "gpt_pilot50_inputs" / "pages.json"))
    args = parser.parse_args()
    result = export_packets(Path(args.state), Path(args.out_dir), pages_json=Path(args.pages_json))
    print(json.dumps({k: v for k, v in result.items() if k != "packets"}, ensure_ascii=False))
    for packet in result["packets"]:
        print(json.dumps({
            "packet_id": packet["packet_id"],
            "reasons": packet["adjudication_reasons"],
            "flags": packet["flags"],
            "presentation_order": packet["presentation_order"],
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
