# Naive RAG

## Tek cümlelik tanım

Naive RAG, soruyu doğrudan gömme vektörüne çevirip vektör veritabanında en benzer parçaları getiren ve bu parçaları modele veren en sade erişim hattıdır.

## Nasıl çalışır

1. Belgeler sayfa veya sabit pencerelerle parçalanır ve E5 modeliyle vektörleştirilir.
2. Parça vektörleri kaynak sayfa ve bölüm bilgisiyle Qdrant'a yazılır.
3. Kullanıcı sorusu `query:` önekiyle aynı modele gömülür.
4. Qdrant tam aramada sorguya en yakın parçaları döndürür.
5. Parça skorları sayfa maksimumuyla fiziksel sayfalara çevrilir; benzersiz ilk 10 sayfa sıralanır.

## Şekil talebi

<!-- ŞEKİL: naive-rag — Solda "Soru" kutusu → "E5 gömme" → "Qdrant tam arama"; üstte "PDF → parça → E5" indeks akışı; sağda "En yakın parçalar → sayfa maksimumu → ilk 10 sayfa" kutusu. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Düşük gecikme ve basit bakım isteyen, anlamsal yeniden ifadelerin sık olduğu tek dilli ya da çok dilli metin erişiminde; diğer yöntemlerin karşılaştırılacağı yalın taban olarak.
- **İşe yaramaz:** Nadir terim, madde numarası veya kısaltma eşleşmesinin kritik olduğu Türkçe hukuki metinlerde tek kanal yetersiz kalabilir. E5 kesmesi uzun sayfaların sonunu görmezden gelir; sorgu yeniden yazılmadığında kısa ya da belirsiz sorular yanlış komşuluğa düşer.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 4 Naive RAG (Dense), E5 ile Qdrant tam aramayı kullanır (Brief §5). "Gömme" ve "Depo / indeks" eksenlerinde ayrıca Dense kontrolü yürütülür (Brief §6). Grup duyarlı Recall@5, Complete@5/10 ve maliyet/gecikme ile değerlendirilir; sonuçlar test koşusu tamamlanana dek yer tutucudur.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §5–6
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (simple_rag)
- [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base)
- [Google Cloud Codelab — Building Agents with RAG](https://codelabs.developers.google.com/codelabs/production-ready-ai-with-gc/7-advanced-agent-capabilities/building-agents-with-retrieval-augmented-generation?hl=en)
