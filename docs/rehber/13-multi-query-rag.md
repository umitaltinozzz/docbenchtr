# Multi-query RAG

## Tek cümlelik tanım

Multi-query RAG, aynı soruyu farklı ifadelerle yeniden üreten birden fazla sorguyu ayrı ayrı arar ve sonuç listelerini RRF ile birleştirir.

## Nasıl çalışır

1. Omurga LLM, özgün sorguya ek olarak 4 farklı sorgu varyantı üretir; toplamda 5 sorgu kullanılır.
2. Her sorgu Hybrid erişim hattından (BM25 + Dense) geçirilerek sayfa sıralaması üretilir.
3. Beş sayfa listesi RRF sabiti 60 ile tek sıralamada birleştirilir; eksik sıralar doldurulmaz.
4. Eşitlikte küçük fiziksel sayfa önce gelir ve benzersiz ilk 10 sayfa döndürülür.
5. Sorgu üretimi ve beş arama dahil tüm çağrı ve token tüketimi ortak bütçeye işlenir.

## Şekil talebi

<!-- ŞEKİL: multi-query — Solda "Sorgu" kutusu; ortada "LLM: 4 ek sorgu üret" kutusundan çıkan beş paralel ok ("S1...S5"), her biri "Hybrid arama" kutusuna; sağda beş listenin "RRF k=60" hunisinde birleşip "Tek sayfa sıralaması"na dönüşmesi. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Kısa, çok anlamlı veya farklı terminolojiyle yazılabilecek sorularda; tek sorgunun kaçırdığı sayfaları alternatif ifadelerle yakalamak için.
- **İşe yaramaz:** Ek 4 sorgu maliyet ve gecikmeyi belirgin artırır; bütçe darsa sorgu sayısı kısılır. Varyantlar aynı yanlış komşuluğa saparsa fuse edilen gürültü artar. Sorgu zaten net ve terim odaklıysa kazanç sınırlı olabilir.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 8 Multi-query RAG, omurganın ürettiği 4 ek sorguyu özgün sorguyla birlikte (toplam 5) RRF ile birleştirir (Brief §5). Sorgu dönüşümü ekseninde ayrı bir ablation olarak da ölçülür. Çevrim içi LLM erişim sistemlerinden biri olduğu için testin ilk koşusuna ek olarak 100 soruluk sabit alt kümede iki kararlılık yürütmesi yapılır.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §5–6, §8.3
- DocBenchTR v1 Denetim Raporu — Ö20, Ö22
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (query_transformations, fusion_retrieval)
- [RAGTurk](https://arxiv.org/abs/2602.03652)
