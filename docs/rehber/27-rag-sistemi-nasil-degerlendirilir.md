# Bir RAG sistemi nasıl değerlendirilir?

## Tek cümlelik tanım

RAG değerlendirmesi, erişim kalitesini, cevap doğruluğunu ve kanıta bağlılığı, hataları ve maliyeti birbirinden ayrı ölçüp belirsizlikle birlikte raporlama işidir.

## Nasıl çalışır

1. **Görev ve etiket:** Belgesi bilinen sorular için zorunlu kanıt grupları ve her grubun alternatif sayfa kümeleri tanımlanır; cevapsız sorular ayrı tutulur.
2. **Erişim metrikleri:** İlk k sayfada bir alternatifin tamamı bulunursa grup karşılanır. Birincil ölçüt soru ortalamalı Recall@5'tir; Recall@1/10, Complete@5/10, RR@10 ve grup duyarlı nDCG@10 eklenir.
3. **Cevap değerlendirmesi:** İlk beş benzersiz sayfa ortak şablonla bir cevap modeline verilir; hakem zorunlu iddialara göre tam/kısmi/yanlış ve sağlanan kanıta göre dayanaklılık puanlar. Doğru ret, yanlış ret, kapsam ve teknik hata ayrı raporlanır.
4. **İstatistik:** Aynı çekilişleri kullanan eşleştirilmiş bootstrap ile %95 güven aralığı, işaret çevirme/permütasyon ve Holm düzeltmesi uygulanır; anlamsız fark eşdeğerlik sayılmaz.
5. **Maliyet ve kararlılık:** İndeks, sorgu, cevap ve hakem maliyetleri ayrılır; p50/p95 gecikme, soğuk/sıcak önbellek ve LLM'li sistemlerde 100 soruluk iki ek yürütme raporlanır.

## Şekil talebi

<!-- ŞEKİL: degerlendirme-katmanlari — Dört yatay katman: "Kanıt grupları/etiketler" → "Erişim metrikleri" ve "Cevap hakemi" paralel → "İstatistik (bootstrap, Holm)" → "Maliyet ve gecikme"; her katman arasında yukarıdan aşağı ok. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Yöntem seçimini kanıta bağlamak, erişim hatası ile cevap hatasını ayırmak ve ölçek/maliyet dengesini kurmak gerektiğinde.
- **İşe yaramaz:** Yalnız genel bir "başarı yüzdesi" raporlamak yanıltıcıdır. Küçük örneklemde veya tek belgede güçlü üstünlük iddiası kurulamaz; sentetik sorular ve tek hakem sonuçları insan doğrulaması yerine geçmez. Pasaj düzeyi qrels, alternatifli kanıt yapısını kaybeder.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de tüm 21 sistem ve 7 eksen bu protokolle (Brief §8) ölçülür. İlgili çalışmalar farklı birimler kullanır: RAGTurk Türkçe Wikipedia/web üzerinde parça düzeyinde yedi aşamayı karşılaştırır; OCRTurk Türkçe OCR'yi öğe düzeyinde ölçer; Turkish RAG Benchmark doküman/chunk düzeyinde kalır. DocBenchTR'nin farkı Türkçe, beş alanlı, fiziksel PDF sayfası düzeyinde çoklu/alternatif kanıt gruplarını ortak cevap ve maliyetle birlikte ölçmesidir; bu bir "ilk" iddiası değildir.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §8
- DocBenchTR v1 Denetim Raporu — §9
- [RAGTurk](https://arxiv.org/abs/2602.03652) · [OCRTurk](https://arxiv.org/abs/2602.03693) · [Turkish RAG Benchmark](https://github.com/Turkish-RAG-Benchmark/turkish-rag-benchmark)
- [BEIR](https://arxiv.org/abs/2104.08663) · [MTEB](https://arxiv.org/abs/2210.07316) · [ViDoRe](https://arxiv.org/abs/2407.01449) · [MultiHop-RAG](https://arxiv.org/abs/2401.15391)
- [Synthetic Test Collections for Retrieval Evaluation](https://arxiv.org/abs/2405.07767)
