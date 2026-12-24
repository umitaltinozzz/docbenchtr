# Vektör veritabanı nedir, ne zaman gerekir?

## Tek cümlelik tanım

Vektör veritabanı, gömme vektörlerini benzerlik araması yaparak saklayan, filtreleme ve yaklaşık en yakın komşu erişimini sunan depodur.

## Nasıl çalışır

1. Parça vektörleri kimlik, belge ve sayfa meta verisiyle birlikte depoya yazılır.
2. Sorgu vektörü aynı modelle üretilir ve depoya aranacak vektör olarak gönderilir.
3. Depo, tam arama ya da HNSW gibi bir yaklaşık komşu indeksiyle en yakın vektörleri bulur.
4. İsteğe bağlı metadata filtresi sonuçları daraltır.
5. Depo, parça kimlikleri ve mesafeleri döndürür; üst katman bunları fiziksel sayfa sıralamasına çevirir.

## Şekil talebi

<!-- ŞEKİL: vektor-db-karsilastirma — Ortada "Vektör veritabanı" kutusu; solunda "NumPy tam arama", sağında "Qdrant exact / HNSW" ve "OpenSearch"; altta iki eksen: doğruluk (ANN Recall@10) ve gecikme (soğuk/sıcak). -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Koleksiyon milyonlarca parçaya çıktığında, çok kullanıcılı ve sürekli güncellenen serviste, metadata filtresiyle birlikte ölçeklenebilir arama gerektiğinde.
- **İşe yaramaz:** Küçük koleksiyonda NumPy ile tam arama daha basit ve kesindir; yaklaşık indeks doğruluk kaybı getirebilir. Vektör veritabanı sözcüksel eşleşmeyi tek başına çözmez; nadir terim ve madde numarası için BM25 gerekir.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de depo ekseni NumPy tam arama (taban), Qdrant exact, Qdrant HNSW ve OpenSearch (BM25 + k-NN) seçeneklerini aynı vektörlerle karşılaştırır (Brief §6; Denetim Ö23). Amaç "vektör DB ne değiştirir?" sorusunu doğruluk ve gecikme olarak yanıtlamaktır. Naive RAG (sistem 4) Qdrant tam aramayı kullanır.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §5–6
- DocBenchTR v1 Denetim Raporu — Ö23
- [MTEB](https://arxiv.org/abs/2210.07316)
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md)
