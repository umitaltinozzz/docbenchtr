# Hybrid search ve RRF

## Tek cümlelik tanım

Hybrid search, sözcüksel (BM25) ve yoğun (vektör) arama listelerini birleştirir; RRF (Reciprocal Rank Fusion) bu listeleri sıra numaralarına dayanarak tek sıralamaya indirger.

## Nasıl çalışır

1. Aynı sorgu ile BM25 ve Dense kanalları ayrı ayrı çalıştırılır; her kanal tam sayfa listesi üretir.
2. Her sayfa için RRF katkısı `1 / (k + sıra)` ile hesaplanır; DocBenchTR'de sabit `k = 60` kullanılır.
3. Bir sayfanın yalnız bir kanalda geçmesi durumunda diğer kanaldan katkı gelmez; eksik sıra doldurulmaz.
4. Füzyon skorları büyükten küçüğe sıralanır; eşitlikte küçük fiziksel sayfa önce gelir.
5. İlk 10 benzersiz sayfa döndürülür ve eşitlik oranı kaydedilir.

## Şekil talebi

<!-- ŞEKİL: hibrit-rrf — Solda "Sorgu" kutusu; iki paralel dal: üstte "BM25 sıralı sayfalar", altta "Dense sıralı sayfalar"; ortada "RRF k=60" birleştirme kutusu; sağda "Füzyon sıralaması" ve eşitlikte "küçük sayfa önce" notu. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Birebir terim eşleşmesi ile anlamsal yakınlığın birlikte gerektiği belgelerde; iki kanalın hataları birbirini kısmen dengelediğinde. Sorgu ve sonuç işleme ablasyonlarının sabit tabanı olarak da idealdir.
- **İşe yaramaz:** Kanallardan biri tamamen alakasız gürültü üretiyorsa füzyon bu gürültüyü de sıralamaya taşır. RRF skor büyüklüklerini değil sıraları kullanır; kalibre edilmiş olasılık isteyen uygulamalarda yetersizdir. Aday derinliği düşükse birleştirme kazancı sınırlı kalır.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 5 Hybrid (RRF), tam BM25 ve Dense sayfa listelerini RRF sabiti 60 ile birleştirir (Brief §5). Aynı zamanda yedi teknik eksenin sabit tabanıdır (Brief §6). Karşılaştırmalarda birincil aile, diğer sistemlerin Hybrid'e karşı Recall@5 farklarıdır; aday derinliği ve eşitlik oranı ayrıca raporlanır.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §5–6
- DocBenchTR v1 Denetim Raporu — Ö20, Ö22
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (fusion_retrieval)
- [Google Cloud Codelab — Building Agents with RAG](https://codelabs.developers.google.com/codelabs/production-ready-ai-with-gc/7-advanced-agent-capabilities/building-agents-with-retrieval-augmented-generation?hl=en)
