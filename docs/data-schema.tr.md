# DocBenchTR v1 — Sürümlü veri ve çıktı şemaları (taslak)

Bu belge `docbenchtr/v1/` içindeki uygulanan sözleşmeleri özetler. Ayrıntılı doğrulama kodda ve testlerdedir; bu dosya tek başına kabul kanıtı değildir.

## 1. Belge kaydı (`data/v1/sources.json`, `docbenchtr/v1/corpus/model.py`)

Zorunlu alanlar: `document_id`, `code`, `field` (beş alandan biri), `title`, `institution`, `family`, `language` (`tr`), `source_url`, `final_url`, `sha256` (64 hex), `bytes`, `pdf_page_count` (PDF okuyucusunun fiziksel sayfası), `text_extractor`, `extraction_config`, `text_page_count`, `pages_zero_text`, yapı bayrakları (`headings`, `plain_text`, `tables`, `figures_formulas`, `scanned`), `likely_scanned`, `scan_verified_by_image`, dönem/sürüm, dağıtım notu ve erişim tarihi. Aynı SHA-256 ile iki kopya bağımsız belge sayılmaz.

## 2. Sayfa temsili (`docbenchtr/v1/corpus/pages.py`)

Her fiziksel sayfa (boş ve taranmış dahil) tek kayıttır: `document_id`, `page_number` (1 tabanlı), `text`, `text_source` (`text_layer|ocr|empty|unavailable`), `ocr_required`, `ocr_applied`, `image_sha256`, `image_path`. Ortak metin/OCR ve görsel erişim aynı sayfa görüntüsünü kullanır. Sayfa sayısı PDF okuyucusuyla doğrulanır; eksik çıkarım boş sayfayla tamamlanır, fazla çıkarım hata verir.

## 3. Parça/yaprak (`docbenchtr/v1/chunking/`)

`ChunkUnit`: `chunk_id`, `document_id`, `page_number`, `text`, `section_path`, `structure_based`, `window_index`, `token_count`, `token_start`, `token_end`, `leaf_id`, `provided_context_pages`. Fiziksel sayfa sınırı aşılmaz; yapı bulunmazsa sabit pencere ve oran kaydı tutulur. E5 penceresi önek + özel token dahil 512 sınırını aşmaz, %15 örtüşme kullanılabilir içerikten hesaplanır.

## 4. Soru kaydı (`docbenchtr/v1/questions/schema.py`)

`question_id` nötr ve kalıcıdır (`q` + 8 hex); belge/alan/tür/sayfa içermez. Zorunlu alanlar:

- Kimlik ve köken: `question_id`, `document_id`, `original_question`, `question`, `edit_history`, `generator_model`, `generator_revision`, `prompt_hash`, `seed`, `guide_version`, `origin`, `split`.
- Karar: `answerable`, `question_type` (altı tür), `difficulty` (1–3), `difficulty_reason`, `tags`.
- Kanıt: `evidence_groups` (`{"id":"A","alternatives":[[10],[80]]}`), `required_claims` (grup kimliğine bağlı iddialar), `reference_answer`, `evidence_spans` (her alternatifin her sayfası için sayfa + quote veya görsel bölge), `negative_evidence_pages`, `unanswerable_reason`.
- Denetim: `annotations` (B ve C yalnız kilitli ilk kararlar), `adjudication`, `human_audit` (gerçek insan kararı yazılmadıkça `null`).
- Hipotez metadata’sı (`metadata`, `question-metadata-v1`): `has_proper_name`, `proper_name_terms`, `has_date`, `date_terms`, `has_article_number`, `article_number_terms`, `paraphrase_level` (0|1|2|null), `requires_multi_step`, `reasoning_steps`, `evaluation_group` (`main`, `control_direct_location`, `main_rejected_direct_location`). Anotatör bağımsız etiketleri `metadata_labels` altında kilitli kayda girer. Belge özellikleri (`data/v1/document_features.json`, `document-features-v1`): `pdf_page_count`, `length_bucket`, `heading_coverage`, `heading_density_per_page`, `hierarchy_depth`, `heading_quality_score/class`, `table_like_ratio`, `formula_like_ratio`, `scan_like_ratio`, `structural_complexity_score/class`. Eşikler ve H1–H7 analizi `docs/plan/HIPOTEZ-DOGRULAMA-PLANI.md` ve `docbenchtr/v1/hypotheses/` altındadır.

Cevapsız soru: `answerable=false`, `reference_answer=null`, `evidence_groups=[]`, `required_claims=[]`, `evidence_spans=[]`, gerekçe ve yakın yanıltıcı sayfalar.

## 5. Anotasyon ve uyum (`questions/annotation.py`, `agreement.py`)

İlk tur kaydı kilitlenmeden karşılaştırılamaz; kilitli kayıt değiştirilemez. Hakem yalnız iki kayıt kilitlendikten sonra, kimlikler gizlenerek çalışır. `apply_edit` `original_question` ve `edit_history` korur; anlam/kanıt/tür değişiminde `needs_reverification=true` olur. Uyum raporu karar κ (3 sınıf ve ikili), tür κ, sayfa tam eşleşmesi, Jaccard ve grup yapısı eşleşmesini paydalarıyla verir.

## 6. Koşu kaydı (`run/engine.py`, `systems/base.py`)

Her satır `idempotency_key` ile JSONL'e atomik eklenir. Zorunlu çıktı alanları: `final_ranked_pages` (en fazla 10 benzersiz, 1 tabanlı geçerli fiziksel sayfa), skorlar, `visited_pages`, `cited_pages`, `calls`, `input_tokens`, `output_tokens`, `latency_ms`, `error_reason`, `trace`, `status` (`completed|budget_exhausted|failed|not_run`), `budget_exhausted` (boolean), `tool_calls`, `retrieval_trace`. Kesilen JSONL satırı karantinaya alınır; yinelenen kimlik hata verir; eksik işler yayımlanmaya hazır sayılmaz.

## 7. Değerlendirme (`evaluate/`)

- Birincil erişim: cevaplanabilir test sorularında soru ortalamalı Recall@5.
- İkincil erişim: Recall@1/10, Complete@5/10, RR@10, grup duyarlı nDCG@10 (IDCG DP, 16 altın sayfaya kadar kesin; IDCG=0 tanımsız).
- Ağırlıklandırma: soru ortalaması, belge eşit ağırlıklı ortalama, beş alan eşit ağırlıklı ortalama.
- İstatistik: alan→belge→kanıt kümeleri hiyerarşik eşleştirilmiş bootstrap (10.000), belge düzeyi işaret çevirme testi, kesin iki taraflı işaret testi (bağlar hariç), Holm düzeltmesi, belge dışlama duyarlılığı.
- Cevap: tam/kısmi/yanlış, doğru ret, yanlış ret, kapsam, cevaplananlarda doğruluk, teknik hata (doğru ret sayılmaz), kanıt koşuluna bağlı tablo.

## 8. Qrels ve gönderim (`report/`)

Standart sayfa düzeyli qrels TSV (`question_id`, `document_id`, `page_number`, `relevance`) yanında gruplu kanıt `docbenchtr-groups-v1` JSON'u yayımlanır. Gönderim şeması `docbenchtr-submission-v1`: `system {name, version, mode, config_hash, run_id}`, `rankings [{question_id, document_id, ranked_pages, scores?, status?}]`, `submission_class` (`open_test_submission` veya `independently_verified`). Site dışa aktarımı beş alan sütunu, genel başarı/maliyet, örneklem/belirsizlik/durum, ayrı hata/not_run/not_available/not_funded durumları ve süre–token için ayrı paneller içerir.
