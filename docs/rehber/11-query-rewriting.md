# Query rewriting

## Tek cümlelik tanım

Query rewriting, kullanıcının kısa ya da belirsiz sorgusunu arama için daha açık, anahtar terimleri belirgin ve arama motorunun eşleştirebileceği bir biçime yeniden yazma adımıdır.

## Nasıl çalışır

1. Orijinal soru ve yalnızca belge kimliği omurga LLM'e verilir; soru türü veya gold bilgi verilmez.
2. LLM, bağlamdan bağımsız tek bir yeniden yazılmış sorgu üretir.
3. Yeniden yazılan sorgu seçilen kanalda (BM25, Dense veya Hybrid) aranır.
4. İsteğe bağlı olarak orijinal sorgunun sonucu da karşılaştırma amaçlı tutulur.
5. Sistem yine fiziksel sayfa sıralaması ve iz kaydı döndürür; tüketilen çağrı ve token ortak bütçeye sayılır.

## Şekil talebi

<!-- ŞEKİL: query-rewrite — Solda "Kullanıcı sorusu" kutusu; ortada "Omurga LLM: sorguyu yeniden yaz" kutusu; sağda "Yeniden yazılmış sorgu" ve "Erişim" kutuları; altta "Orijinal soru"dan erişime kesik ok. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Kısa, günlük dilde veya eksiltili yazılmış sorguların belge terminolojisine yaklaştırılması gerektiğinde; Türkçe eklerin ve eş anlamlıların birebir eşleşmeyi zorlaştırdığı durumlarda.
- **İşe yaramaz:** Yeniden yazma sorgunun niyetini kaydırırsa doğru sayfa kaçar; ayrıca her sorguda ek LLM çağrısı gecikme ve token maliyeti getirir. Madde numarası gibi birebir ipuçları yeniden yazımda kaybolabilir.

## DocBenchTR'de sonucu

{{SONUÇ}}

Query rewriting ayrı bir leaderboard sistemi değil, "Sorgu dönüşümü" ekseninin bir seçeneğidir (Brief §6); sabit Hybrid tabanına göre tek değişiklikle ölçülür. Sonuçlar grup duyarlı Recall@5, Δ ve maliyetle raporlanır. Türkçe literatürde RAGTurk sorgu netleştirmenin rerank ile birlikte etkili olabileceğini bildirir; bu DocBenchTR ölçümü değildir.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §6
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (query_transformations)
- [RAGTurk](https://arxiv.org/abs/2602.03652) · [kod](https://github.com/metunlp/ragturk)
- [Google Cloud Codelab — Building Agents with RAG](https://codelabs.developers.google.com/codelabs/production-ready-ai-with-gc/7-advanced-agent-capabilities/building-agents-with-retrieval-augmented-generation?hl=en)
