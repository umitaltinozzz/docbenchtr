# Re-ranking (LLM ve cross-encoder)

## Tek cümlelik tanım

Re-ranking, erişim aşamasının getirdiği aday sayfaları sorgu ve sayfa içeriğini birlikte okuyarak yeniden, daha isabetli bir sıraya koyma adımıdır.

## Nasıl çalışır

1. Hybrid erişim ilk 20 benzersiz sayfayı aday olarak getirir; havuzda daha az sayfa varsa hepsi alınır.
2. **LLM rerank:** Omurga LLM, 20 adayın tam permütasyonunu tek çağrıda sıralar.
3. **Cross-encoder rerank:** `BAAI/bge-reranker-v2-m3` her sorgu-sayfa çiftine ayrı alaka skoru verir ve skora göre sıralar.
4. Nihai listeden ilk 10 sayfa döndürülür.
5. Sunulan aday sırasına duyarlılık, kazanılan/kaybedilen kanıt grupları ve Recall@20 ayrı raporlanır.

## Şekil talebi

<!-- ŞEKİL: rerank — Solda "Hybrid ilk 20 sayfa" kutusu; ortada iki paralel kutu: "LLM tam permütasyon" ve "Cross-encoder nokta skorları"; sağda "Yeniden sıralanmış ilk 10" kutusu; altta "Recall@20 tavanı" ölçü çizgisi. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** İlk erişim doğru sayfayı aday havuzuna sokuyor ama üst sıralara taşıyamıyorsa; çoklu kanıt ve çeldirici sorularda ilk beşin kalitesi kritikse.
- **İşe yaramaz:** Doğru sayfa ilk 20'ye hiç girmediyse rerank kurtaramaz. LLM rerank'inde aday sırası yanlılığı, belirteç maliyeti ve token bütçesi riski vardır; cross-encoder ise ek model yükleme ve GPU maliyeti getirir. Uzun sayfaların kırpılması skoru bozabilir.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 6 Hybrid + LLM rerank, ilk 20 benzersiz sayfanın tam permütasyonunu üretir (Brief §5). "Sonuç işleme" ekseninde LLM rerank ve cross-encoder (`BAAI/bge-reranker-v2-m3`) aynı Hybrid ilk 20 listesiyle karşılaştırılır (Brief §6, kural 6). Pilot Run 3'teki Recall@20 = 1,000 yeni omurga (Qwen3.5-9B) için geçme eşiği değildir.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §5–6
- DocBenchTR v1 Denetim Raporu — Ö20, Ö27
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (reranking)
- [RAGTurk](https://arxiv.org/abs/2602.03652)
