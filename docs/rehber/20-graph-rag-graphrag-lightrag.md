# Graph RAG: GraphRAG, LightRAG

## Tek cümlelik tanım

Graph RAG, belgelerden çıkarılan varlık ve ilişkilerden bilgi grafiği kurarak erişimi metin parçasının yanında graf komşulukları ve topluluk özetleri üzerinden de yapan aileye verilen addır.

## Nasıl çalışır

1. Omurga LLM belge metinlerinden varlık ve ilişki üçlüleri çıkarır; her kayıt kaynak parça ve sayfaya bağlanır.
2. **GraphRAG:** Varlık grafiği topluluklara ayrılır ve topluluk raporları üretilir. Yerel aramada sorguya yakın varlıklardan metin birimlerine (text unit), ilişkilere ve topluluk raporlarına gidilir.
3. **LightRAG:** Çift düzeyli varlık/ilişki ve metin parçası erişimi kullanılır; hybrid modu local ve global sonuçları birleştirir.
4. Seçilen kaynak parçalar fiziksel sayfalara çevrilir ve sıralama olarak döndürülür.
5. Her düğümün kaynak parça → sayfa → PDF hash izi saklanır.

## Şekil talebi

<!-- ŞEKİL: graph-rag — Solda "Parçalar" kutusu; "LLM: varlık/ilişki çıkarımı" ile sağda düğüm ve kenarlardan oluşan graf; grafın üstünde "topluluk özetleri"; altta "sorguya yakın düğümler → kaynak text unit → fiziksel sayfalar" akışı. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Varlıklar arası ilişkilerin ve birden fazla bölüme yayılan bağlantıların önemli olduğu sorularda; bütün koleksiyona dair tematik sorularda topluluk özetleri yardımcı olabilir.
- **İşe yaramaz:** Graf çıkarımı ve topluluk özetleri indeksleme maliyetini ciddi artırır. Türkçe varlık çıkarımı ve çok parçalı belgelerde gürültü oluşabilir. Grafiğin sonuç üretmesi sayfa erişimiyle karıştırılmamalıdır; kaynak metin birimi izi yoksa sayfa kanıtı doğrulanamaz.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 13 Microsoft `graphrag` local search, sistem 14 `HKUDS/LightRAG` hybrid moduyla temsil edilir (Brief §5). Cevap üretmek değil, kaynak `text_unit` → parça → fiziksel sayfa sıralaması çıkarmak esastır (Denetim Ö20, Ö21). LightRAG'de kaynak parça sırası korunur; GraphRAG için bakım modu ve yüksek indeks maliyeti not edilir.

## Kaynaklar

- [microsoft/graphrag](https://github.com/microsoft/graphrag) · [Local Search](https://microsoft.github.io/graphrag/query/local_search/) · [From Local to Global](https://arxiv.org/abs/2404.16130)
- [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)
- DocBenchTR v1 Uygulama Brief'i — §5
- DocBenchTR v1 Denetim Raporu — Ö20–Ö21
