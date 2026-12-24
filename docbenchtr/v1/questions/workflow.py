"""Model-role independence and blind prompt builders (K7, K11, Ö18, S3)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..protocol import GUIDE_VERSION, TYPE_PRIORITY, TYPE_TARGETS


class RolePolicyError(ValueError):
    """Raised when generator/annotator/adjudicator independence is violated."""


BOUND_KEYS = (
    "reference_answer", "evidence_groups", "required_claims", "evidence_spans",
    "question_type", "difficulty", "builder_rationale", "negative_evidence_pages",
    "recommended_decision",
)


@dataclass(frozen=True)
class ModelFamilyAssignment:
    generator: str
    annotator_b: str
    annotator_c: str
    adjudicator: str
    answer_judge: str
    backbone: str = "Qwen/Qwen3.5-9B"

    @staticmethod
    def _family(name: str) -> str:
        return str(name).strip().casefold()

    def validate(self) -> list[str]:
        families = {
            "generator": self._family(self.generator),
            "annotator_b": self._family(self.annotator_b),
            "annotator_c": self._family(self.annotator_c),
            "adjudicator": self._family(self.adjudicator),
            "answer_judge": self._family(self.answer_judge),
        }
        errors: list[str] = []
        for role, family in families.items():
            if not family:
                errors.append(f"{role} family is empty")
            if "qwen" in family:
                errors.append(f"{role} must not use the Qwen backbone family")
        if families["generator"] == families["annotator_b"]:
            errors.append("generator A and annotator B must be different families")
        if families["generator"] == families["annotator_c"]:
            errors.append("generator A and annotator C must be different families")
        if families["annotator_b"] == families["annotator_c"]:
            errors.append("annotators B and C must be different families")
        return errors

    def report(self) -> dict[str, Any]:
        errors = self.validate()
        b_family = self._family(self.annotator_b)
        c_family = self._family(self.annotator_c)
        adj = self._family(self.adjudicator)
        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "roles": {
                "generator": self.generator,
                "annotator_b": self.annotator_b,
                "annotator_c": self.annotator_c,
                "adjudicator": self.adjudicator,
                "answer_judge": self.answer_judge,
                "backbone": self.backbone,
            },
            "adjudicator_is_b_or_c_family": adj in (b_family, c_family),
            "adjudicator_preference_reporting_required": adj in (b_family, c_family),
            "adjudicator_shares_generator_family": adj == self._family(self.generator),
            "weekly_18_feb_note": "18 Dec 2026: generator A and adjudicator both OpenAI/Codex; report this shared family explicitly.",
        }


def adjudicator_preference_stats(adjudications: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Report how often the adjudicator chose B's vs C's side when applicable."""
    counts = {"preferred_b": 0, "preferred_c": 0, "new_or_same": 0}
    for item in adjudications:
        side = item.get("preferred_side")
        if side == "B":
            counts["preferred_b"] += 1
        elif side == "C":
            counts["preferred_c"] += 1
        else:
            counts["new_or_same"] += 1
    total = counts["preferred_b"] + counts["preferred_c"]
    return {
        **counts,
        "decisive_count": total,
        "preference_rate_b": counts["preferred_b"] / total if total else None,
        "preference_rate_c": counts["preferred_c"] / total if total else None,
        "note": "B/C family adjudicator preference reported per K11; identities hidden from adjudicator.",
    }


def build_generator_prompt(
    *,
    document_title: str,
    document_id: str,
    page_text: str,
    page_numbers: Sequence[int],
    n_questions: int,
    guide_version: str = GUIDE_VERSION,
    seed: int = 0,
) -> str:
    """Prompt for question generator A. Only the target document text is given."""
    type_lines = "\n".join(
        f"- {qtype}: toplam hedef {TYPE_TARGETS[qtype][0]}"
        for qtype in TYPE_PRIORITY
    )
    return f"""Sen DocBenchTR v1 soru üreticisi A'sın. Yalnızca aşağıdaki belge alıntısında kanıtı olan Türkçe sorular üret.
Kılavuz sürümü: {guide_version}. Tohum: {seed}.

Belge: {document_title} (document_id={document_id})
Fiziksel sayfalar: {list(page_numbers)}

Kurallar:
- Soru tek başına anlaşılır olmalı; erişim öncesi bilinmeyen "bu maddede", "yukarıdaki" bağlamı kullanılmamalı.
- Evet/hayır sorusu yazma. Ana sette sayfa/madde/şekil/tablo numarası verme; tarih, kurum, dönem ve birim gerekliyse koru.
- Sağlık ve finans soruları yalnız bu belge sürümündeki bilgiye dayanmalı; kişisel tavsiye/güncel dış bilgi isteme.
- Cevapsız soru: belgede gerçekten bulunmayan ama belgeyle ilgili açık bilgi sorusu; bu durumda kanıt grupları boş, referans null, gerekçe ve yakın yanıltıcı sayfalar yazılır.
- Her zorunlu iddia ayrı `evidence_groups` grubudur; grup alternatifleri birlikte gereken fiziksel sayfa listeleridir. En küçük yeterli kanıtı ver; alıntı, zorunlu iddia ve örnek cevap ayrı alanlardır.
- Ana tür önceliği: {TYPE_PRIORITY}. Yan özellikleri etiket olarak koru.
- `tags` yalnız şu kontrollü değerlerden seçilir: paraphrase, distractor, requires_table, requires_visual, figure, ocr, numeric_unit, cross_section, unanswerable, control_direct_location.
{type_lines}

Ek metadata alanları (her taslakta `metadata` nesnesi olarak doldur):
- `has_proper_name`: soru özel isim/kurum/kişi/yer adı içeriyor mu (boolean).
- `has_date`: tarih, yıl veya dönem bilgisi içeriyor mu (boolean).
- `has_article_number`: madde numarasına doğrudan atıf içeriyor mu (boolean; ana sette ret, yalnız ayrı kontrol grubunda kullanılır).
- `paraphrase_level`: 0 = kaynak terimlere yüzeysel yakın, 1 = orta düzey yeniden ifade, 2 = güçlü/eşanlamlı yeniden ifade (0|1|2).
- `requires_multi_step`: yanıt için birden fazla kanıt parçası/çıkarım adımı gerekiyor mu (boolean).
- `reasoning_steps`: gereken çıkarım adımı sayısı (1, 2 veya 3+ tam sayı).

Çıktı yalnız JSON: {{"drafts":[{{"original_question":"...","answerable":true,"question_type":"direct_fact","difficulty":1,"difficulty_reason":"...","evidence_groups":[{{"id":"A","alternatives":[[sayı]]}}],"required_claims":[{{"group_id":"A","text":"..."}}],"reference_answer":"...","evidence_spans":[{{"group_id":"A","alternative_index":0,"page":sayı,"quote":"...","visual_region":null}}],"negative_evidence_pages":[],"unanswerable_reason":null,"tags":[],"origin":"model_generated","metadata":{{"has_proper_name":false,"has_date":false,"has_article_number":false,"paraphrase_level":1,"requires_multi_step":false,"reasoning_steps":1}}}}]}}
İstenen taslak sayısı: {n_questions}

Belge metni:
{page_text}
"""


def build_blind_annotation_prompt(
    *,
    question_text: str,
    document_id: str,
    page_count: int,
    tools_description: str | None = None,
) -> str:
    """Blind annotator prompt B/C: only question + document-wide search access.

    No builder suggestion, source page, type, answer or other annotator's
    decision is included.  Output must be a JSON decision record.
    """
    tools = tools_description or (
        "Belgenin tüm sayfalarında sözcüksel, yoğun ve yapısal arama; "
        "sayfa metni ve sayfa görüntüsü okuma araçları"
    )
    prompt = f"""Sen DocBenchTR v1 kör anotatörüsün. Yalnız soru ve hedef belge üzerinde bağımsız arama yapacaksın.
Hiçbir üretici önerisi, önerilen tür, kaynak sayfa, cevap veya diğer anotatörün kararı sana gösterilmez.

document_id: {document_id} (fiziksel sayfa sayısı: {page_count})
Kullanılabilir araçlar: {tools}
Soru: {question_text}

Görev: Belgenin tamamında bağımsız ara. Cevaplanabilirliği, en küçük yeterli kanıt gruplarını ve alternatif sayfa kümelerini, her zorunlu iddiayı, örnek cevabı ve varsa ret kodunu (R1-yanlis-kaynak, R2-belirsiz, R3-baglamsiz, R4-kopya, R5-mevcut-hukuk, R6-dis-bilgi, R7-yinelenen) belirle. Cevapsızsa belge genelinde arama yap, yakın yanıltıcı sayfaları ve nedeni yaz. Tablo/şekilde birim, dönem, satır/sütun ve dipnotu kontrol et.
Bağımsız metadata etiketlerini de doldur:
- `has_proper_name`: özel isim/kurum/kişi/yer adı var mı (boolean).
- `has_date`: tarih/yıl/dönem var mı (boolean).
- `has_article_number`: doğrudan madde numarası atfı var mı (boolean; ana sette ret, ayrı kontrol grubu).
- `paraphrase_level`: 0 yüzeysel, 1 orta, 2 güçlü yeniden ifade (0|1|2).
- `requires_multi_step`: birden fazla kanıt/çıkarım adımı gerekiyor mu (boolean).
- `reasoning_steps`: 1, 2 veya 3+ (tam sayı).

Çıktı yalnız JSON:
{{"question_id":"...","decision":"accept|edit|reject","question_type":"unanswerable|table_visual|cross_section|distractor|paraphrase|direct_fact","answerable":true,"difficulty":1,"evidence_groups":[],"required_claims":[],"reference_answer":null,"evidence_spans":[],"reject_code":null,"rationale":"...","search_trace":["..."],"metadata":{{"has_proper_name":false,"has_date":false,"has_article_number":false,"paraphrase_level":1,"requires_multi_step":false,"reasoning_steps":1}},"locked":false}}
"""
    return prompt


def _anonymize_record(record: Mapping[str, Any], label: str) -> dict[str, Any]:
    blinded = {
        "label": label,
        "decision": record.get("decision"),
        "answerable": record.get("answerable"),
        "question_type": record.get("question_type"),
        "evidence_groups": record.get("evidence_groups"),
        "required_claims": record.get("required_claims"),
        "reference_answer": record.get("reference_answer"),
        "reject_code": record.get("reject_code"),
        "rationale": record.get("rationale"),
    }
    return blinded


def build_adjudication_prompt(
    *,
    question_text: str,
    record_b: Mapping[str, Any],
    record_c: Mapping[str, Any],
    document_id: str,
    tools_description: str | None = None,
) -> str:
    """Anonymized adjudication prompt: annotator identities removed (K11)."""
    candidate_1 = _anonymize_record(record_b, "Aday 1")
    candidate_2 = _anonymize_record(record_c, "Aday 2")
    tools = tools_description or "Belge sayfalarında arama, sayfa metni ve görüntü okuma"
    return f"""Sen DocBenchTR v1 bağımsız uyuşmazlık hakemisin. Aday 1 ve Aday 2 kimlikleri gizlenmiştir; belgeye ve gerekçelere bakarak nihai kararı ver.
document_id: {document_id}
Kullanılabilir araçlar: {tools}
Soru: {question_text}

Aday 1: {json.dumps(candidate_1, ensure_ascii=False)}
Aday 2: {json.dumps(candidate_2, ensure_ascii=False)}

Çıktı yalnız JSON:
{{"decision":"accept|edit|reject","rationale":"...","preferred_side":"Aday 1|Aday 2|yeni","final_question_type":"...","final_answerable":true,"final_evidence_groups":[],"final_required_claims":[],"final_reference_answer":null}}
"""


def build_answer_judge_prompt(
    *,
    question_text: str,
    reference_answer: str | None,
    required_claims: Sequence[Mapping[str, Any]],
    provided_pages_text: Sequence[Mapping[str, Any]],
    candidate_answer: str,
) -> str:
    """Blind answer judge rubric: no system name, cost or retrieval metadata."""
    return f"""Sen DocBenchTR v1 cevap hakemisin. Sistem adı, maliyeti ve erişim yöntemi sana verilmez.
Önce sağlanan sayfa içeriğine göre dayanaklılığı, sonra zorunlu iddialara göre doğruluğu değerlendir.
Soru: {question_text}
Zorunlu iddialar: {json.dumps(list(required_claims), ensure_ascii=False)}
Referans cevap (varsa): {reference_answer}
Sağlanan sayfalar: {json.dumps(list(provided_pages_text), ensure_ascii=False, default=str)}
Aday cevap: {candidate_answer}

Çıktı yalnız JSON:
{{"verdict":"correct|partial|wrong|abstain","faithfulness":"supported|partially_supported|unsupported","missing_claims":[],"rationale":"..."}}
"""


def assert_prompt_blind(prompt: str, forbidden_values: Sequence[str]) -> None:
    """Raise if a blind prompt accidentally contains forbidden labels/values."""
    normalized = prompt.casefold()
    leaked = [value for value in forbidden_values if value and str(value).casefold() in normalized]
    if leaked:
        raise RolePolicyError(f"Blind prompt contains forbidden content: {leaked}")
