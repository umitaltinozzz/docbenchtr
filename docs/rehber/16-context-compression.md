# Context compression

## Tek cümlelik tanım

Context compression, getirilen sayfa veya parçaların yalnız sorguyla ilgili cümle ve pasajlarını seçip bağlam penceresine daha az ama daha yoğun kanıt koyma işlemidir.

## Nasıl çalışır

1. Erişim katmanı ilk beş benzersiz sayfayı ve bunların sıralamasını belirler.
2. Sıkıştırma adımı, sorgu ile her sayfa metnini omurga LLM'e birlikte verir.
3. Model her sayfadan yalnız cevap için gerekli cümleleri ya da pasajları çıkarır.
4. Sıkıştırılmış kanıt sayfa etiketleri korunarak ortak cevap şablonuna yerleştirilir.
5. Erişilen sayfalar, cevap üreticisine verilen sayfalar ve bağlam token sayısı ayrı kaydedilir.

## Şekil talebi

<!-- ŞEKİL: baglam-sikistirma — Solda "İlk 5 sayfa" yığını; ortada "Sorgu + sayfa → LLM: ilgili cümleleri seç" kutusu; sağda küçülmüş "Sıkıştırılmış bağlam" kutusu ve "Cevap üreticisi"; üstte iki farklı token sayacı: önce/sonra. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Uzun sayfalarda bağlam bütçesi daraldığında cevabı boğmadan ilgili kanıtı öne çıkarmak için; ilgisiz paragrafların cevabı dağıtmasını azaltmak istediğinde.
- **İşe yaramaz:** Sıkıştırma sırasında gereken ayrıntı (dipnot, tablo satırı, istisna) yanlışlıkla atılırsa cevap yanlış veya dayanaksız olur. Ek LLM çağrısı maliyet ve gecikme ekler; erişim sıralamasını iyileştirmez çünkü yalnız cevap aşamasında çalışır.

## DocBenchTR'de sonucu

{{SONUÇ}}

Context compression, "Sonuç işleme" ekseninin yalnız cevap aşamasında ölçülen seçeneğidir (Brief §6, kural 6; Ö25). Erişim metrikleri değişmez; cevap doğruluğu ve dayanaklılık ortak cevap aşamasında sıkıştırma olan/olmayan kanıtla karşılaştırılır. Erişilen ve sağlanan sayfalar ile bağlam token'ları ayrı raporlanır.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §6, §8.4
- DocBenchTR v1 Denetim Raporu — Ö25
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (contextual_compression, relevant_segment_extraction)
- [RAGTurk](https://arxiv.org/abs/2602.03652)
