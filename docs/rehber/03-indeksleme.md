# İndeksleme

## Tek cümlelik tanım

İndeksleme, belge koleksiyonundaki sayfa ve parçaları sorgu anında hızlıca erişilebilir bir yapıya önceden dönüştürme ve kaydetme işlemidir.

## Nasıl çalışır

1. Belge sayfaları fiziksel sayfa numarası korunarak çıkarılır.
2. Metin yapı farkındalıklı ya da sabit pencerelerle parçalara bölünür; her parçaya kaynak sayfa ve üst bölüm yolu bağlanır.
3. Sözcüksel dizin için terimler ve belge içi sıklıklar, yoğun dizin için parça vektörleri hesaplanır.
4. Özet tabanlı veya grafik tabanlı yöntemlerde ek düğümler, kenarlar ve kaynak izleri oluşturulur.
5. Dizin diske yazılır; her kayıt parça → fiziksel sayfa → PDF hash zinciriyle izlenebilir olmalıdır.

## Şekil talebi

<!-- ŞEKİL: indeks-kurulumu — Üstte "PDF sayfaları" kutusu; okla "Parçalama" ve "Gömme" kutularına; altta yan yana "Sözcüksel dizin", "Vektör dizini" ve "Kaynak izi" kutularına oklar. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Koleksiyon birden fazla kez sorgulanacaksa, gecikme ve maliyet sorgu başına ölçülüyorsa, kaynak sayfa izi zorunluysa.
- **İşe yaramaz:** Tek seferlik küçük belgede dizin kurulum maliyeti sorgu tasarrufundan büyük olabilir. Belge sık değişiyorsa artımlı güncelleme olmadan eski indeks yanlış kanıt döndürür. Çıkarım hataları indekse taşınırsa sonraki tüm adımlar bu hatayı tekrarlar.

## DocBenchTR'de sonucu

{{SONUÇ}}

İndeksleme v1'de hem tüm sistemlerin ortak metin tabanını hem de "Depo / indeks" eksenini etkiler (Brief §6). Bu eksende sabit Hybrid tabanı üzerinde NumPy tam arama, Qdrant exact, Qdrant HNSW ve OpenSearch (BM25 + k-NN) karşılaştırılır; indeks boyutu, ANN Recall@10 ve soğuk/sıcak gecikme ayrı kaydedilir. İndeks maliyeti sorgu maliyetinden ayrı tutulur.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §5–6
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md)
- [BEIR](https://arxiv.org/abs/2104.08663)
- [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex)
