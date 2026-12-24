# RAG Rehberi

Bu klasör, DocBenchTR v1 web sitesindeki **RAG Rehberi** sayfalarının Türkçe metinlerini içerir. Her konu ayrı bir Markdown dosyasıdır ve V1-AJAN-BRIEF §9.2'deki sırayı izler. Rehberdeki yöntem anlatımları kaynak araştırma notlarına ve resmî belgelere dayanır; DocBenchTR'ye ait hiçbir deneysel sonuç, koşular tamamlanmadan yazılmaz.

## Dosyalar

### Giriş
- [01-rag-nedir.md](01-rag-nedir.md) — RAG nedir?
- [02-embedding-ve-vektorlestirme.md](02-embedding-ve-vektorlestirme.md) — Embedding ve vektörleştirme
- [03-indeksleme.md](03-indeksleme.md) — İndeksleme
- [04-vektor-veritabani.md](04-vektor-veritabani.md) — Vektör veritabanı nedir, ne zaman gerekir?

### Hazırlık
- [05-belge-isleme-pdf-tika-docling-ocr.md](05-belge-isleme-pdf-tika-docling-ocr.md) — Belge işleme: PDF metin çıkarımı, Tika, Docling, OCR
- [06-chunking.md](06-chunking.md) — Chunking: sabit, yapı farkındalıklı (smart), semantik, small-to-big
- [07-metadata-ve-filtreleme.md](07-metadata-ve-filtreleme.md) — Metadata ve metadata filtreleme

### Erişim
- [08-sozcüksel-arama-bm25-kokleme-grep.md](08-sozcüksel-arama-bm25-kokleme-grep.md) — Sözcüksel arama: BM25, kökleme, grep
- [09-naive-rag.md](09-naive-rag.md) — Naive RAG
- [10-hybrid-search-ve-rrf.md](10-hybrid-search-ve-rrf.md) — Hybrid search ve RRF

### Sorgu tarafı
- [11-query-rewriting.md](11-query-rewriting.md) — Query rewriting
- [12-hyde.md](12-hyde.md) — HyDE
- [13-multi-query-rag.md](13-multi-query-rag.md) — Multi-query RAG
- [14-query-decomposition-ve-multi-hop.md](14-query-decomposition-ve-multi-hop.md) — Query decomposition ve multi-hop RAG

### Sonuç tarafı
- [15-reranking.md](15-reranking.md) — Re-ranking (LLM ve cross-encoder)
- [16-context-compression.md](16-context-compression.md) — Context compression

### Gelişmiş yöntemler
- [17-contextual-retrieval.md](17-contextual-retrieval.md) — Contextual Retrieval
- [18-raptor.md](18-raptor.md) — RAPTOR
- [19-pageindex-vektorless-rag.md](19-pageindex-vektorless-rag.md) — Vektörsüz RAG: PageIndex neden embedding kullanmaz?
- [20-graph-rag-graphrag-lightrag.md](20-graph-rag-graphrag-lightrag.md) — Graph RAG: GraphRAG, LightRAG
- [21-self-rag.md](21-self-rag.md) — Self-RAG
- [22-corrective-rag.md](22-corrective-rag.md) — Corrective RAG
- [23-agentic-rag-ve-mcp.md](23-agentic-rag-ve-mcp.md) — Agentic RAG ve RAG'in bir araç olarak verilmesi (MCP)
- [24-rag-ajan-hafizasi.md](24-rag-ajan-hafizasi.md) — RAG = ajan hafızası
- [25-gorsel-rag-colpali-coliwara-gemini.md](25-gorsel-rag-colpali-coliwara-gemini.md) — Görsel RAG: ColPali, ColQwen2, ColiVara, Gemini Embedding
- [26-uzun-baglam-ve-rag.md](26-uzun-baglam-ve-rag.md) — Uzun bağlam ve RAG

### Kapanış
- [27-rag-sistemi-nasil-degerlendirilir.md](27-rag-sistemi-nasil-degerlendirilir.md) — Bir RAG sistemi nasıl değerlendirilir?
- [28-uretim-tarzi-rag-mimarisi.md](28-uretim-tarzi-rag-mimarisi.md) — Üretim tarzı RAG mimarisi (MinIO, Tika, OpenSearch, Qdrant örneği)

## Her sayfanın yapısı

Her konu dosyası sırasıyla şu bölümleri içerir:

1. **Tek cümlelik tanım** — yöntemi tek cümleyle açıklar.
2. **Nasıl çalışır** — 3–6 numaralı adım.
3. **Şekil talebi** — tasarım ajanına iletilecek `<!-- ŞEKİL: <kısa ad> — <ne gösterilecek> -->` yorumu.
4. **Ne zaman işe yarar, ne zaman yaramaz** — kullanım koşulları ve sınırlar.
5. **DocBenchTR'de sonucu** — v1'de ilgili sistem ve eksen açıklaması ile sonuç yer tutucusu.
6. **Kaynaklar** — araştırma notlarında veya resmî belgelerde görülmüş bağlantılar.

## Yer tutucular

- **`{{SONUÇ}}`** — Koşular tamamlanıp doğrulanınca report/export_site.py tarafından ilgili sistem veya eksenin gerçek sonucu, tablo bağlantısı ve belirsizlik bilgisiyle değiştirilecek yer tutucudur. Şu an hiçbir DocBenchTR test ya da eksen sonucu bu dosyalarda iddia edilmez; yalnız protokol tanımları, pilot/araştırma notlarından gelen bağlamsal bilgiler ve açıkça "DocBenchTR sonucu değildir" diye işaretlenmiş literatür bulguları yer alır.
- **`{{m:...}}`** — İsteğe bağlı ölçüm yolu yer tutucusudur (ör. `{{m:...}}`). Şu aşamada dosyalarda kullanılmamıştır; sonuç doldurulurken ilgili sistem/eksen metriğine bağlanabilir.
- **`<!-- ŞEKİL: ... -->`** — çizilecek şeklin tarifidir; şu an yalnız tarif metnidir.
- **Doğrudan ölçülmeyen konular** — 24 (RAG = ajan hafızası) ve 28 (üretim tarzı örnek mimari) v1 leaderboard'unda puanlanmaz; ilgili bölümde bu açıkça "ölçülmüyor" diye yazılmıştır.

## Doğrulama

Yapı kuralları `tests/v1/test_rehber.py` testiyle denetlenir: 28 dosyanın varlığı, zorunlu bölüm sırası, adım sayısı, `<!-- ŞEKİL:` ve `{{SONUÇ}}` yer tutucuları.
