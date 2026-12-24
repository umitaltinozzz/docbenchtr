# Sözcüksel arama: BM25, kökleme, grep

## Tek cümlelik tanım

Sözcüksel arama, sorgu terimleriyle belge terimlerinin birebir veya köke indirgenmiş örtüşmesine göre sayfa sıralar; BM25 bu örtüşmeyi terim seyrekliği ve belge uzunluğuyla ağırlıklandırır.

## Nasıl çalışır

1. Türkçe metin küçük harfe çevrilir ve Unicode/durak sözcüğü normalizasyonundan geçirilir.
2. Terimler tokenize edilir; kökleme seçeneğinde Türkçe Snowball kökleyicisi ekleri kaldırır.
3. Belge içi IDF, terim sıklığı ve uzunluk normalizasyonuyla her sayfa için BM25 skoru hesaplanır.
4. En yüksek skorlu, benzersiz sayfalar ilk k'ya döndürülür.
5. Grep ajanında ise omurga LLM'e yalnız `grep(regex)` ve `read_page(n)` araçları verilir; ajan desen arayıp sayfa okur.

## Şekil talebi

<!-- ŞEKİL: sozcuk-arama — Üstte "Sorgu terimleri" kutusu; ortada "Normalizasyon → Tokenizer → (opsiyonel) Türkçe kökleyici" zinciri; altta "BM25 skoru" çubukları ve yanında "Grep ajanı: regex → eşleşen satırlar → sayfa oku" kısa akışı. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Madde numarası, terim adı, kısaltma veya rakam gibi birebir eşleşme gerektiren Türkçe hukuki ve teknik metinlerde; düşük maliyetli güçlü bir taban olarak.
- **İşe yaramaz:** Soru belgedeki kelimelerden tamamen farklı ifadelerle yazılmışsa eşleşme kaçabilir. Türkçe ekler yüzünden yalın tokenizer hassasiyeti düşer; kökleme her zaman doğru morfolojik çözümleme değildir. Grep ajanı bütün belgeyi bağlama taşırsa maliyet ve bütçe riski doğurur.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de üç ayrı sistem bu aileyi temsil eder (Brief §5): 1 BM25 (Türkçe tokenizer, sabit k1/b ve belge içi IDF), 2 BM25 + Türkçe Snowball kökleme, 3 Grep ajanı (araç sonuç sayısı, satır ve karakter sınırıyla). Ayrıca Hybrid tabanının sözcüksel kanalı BM25'tir. Metrik önceliği grup duyarlı Recall@5'tir.

## Kaynaklar

- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md)
- [BEIR](https://arxiv.org/abs/2104.08663)
- [Turkish RAG Benchmark — Akademik Metinler](https://github.com/Turkish-RAG-Benchmark/turkish-rag-benchmark)
- DocBenchTR v1 Uygulama Brief'i — §5
