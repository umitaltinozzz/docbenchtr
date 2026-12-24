# Embedding ve vektörleştirme

## Tek cümlelik tanım

Embedding (gömme), metni anlam yakınlığını koruyan sabit boyutlu bir sayı vektörüne çevirme işlemidir; vektörleştirme ise sorgu ve belge parçalarını aynı gömme uzayına taşıyarak benzerlikle aramayı mümkün kılar.

## Nasıl çalışır

1. Belge sayfaları veya parçaları token sınırına uygun pencerelere ayrılır.
2. Her pencere, modelin beklediği "passage:" öneki korunarak gömme modeline verilir.
3. Model metni gizli bir vektöre dönüştürür; vektörler normalize edilip saklanır.
4. Sorgu aynı modelle "query:" önekiyle gömülür.
5. Sorgu vektörü ile belge vektörleri arasındaki kosinüs benzerliği hesaplanır; en yüksek skorlu parçalar sıralanır.

## Şekil talebi

<!-- ŞEKİL: gomme-uzayi — Solda "Sorgu metni" ve "Parça metni" kutuları, ortada aynı "Gömme modeli" kutusuna iki ok, sağda iki vektör ve aralarında "kosinüs benzerliği" ölçüm çizgisi. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Soru ile belge farklı kelimelerle aynı anlamı anlattığında; kısa sorguları uzun pasajlarla eşleştirmenin gerektiği yoğun erişimde.
- **İşe yaramaz:** Model girilen metnin sonunu kırpıyorsa, önekler karıştırılıyorsa veya nadir terim, madde numarası gibi birebir eşleşme gereken ipuçları önemliyse. Eğitim dağılımı dışındaki alanlarda ve düşük kaynaklı dillerde performans düşebilir.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de ana gömme modeli `intfloat/multilingual-e5-base` (sabit revizyon) ve gömme ekseninde model değişimi olarak `bge-m3` ölçülür (Brief §4, §6). E5'in 512 token sınırı K3 gereği önek dahil pencerelenir ve kesilen token sıfır olmalıdır. Görsel gömme satırları 19–21 arası sistemlerde ele alınır.

## Kaynaklar

- [intfloat/multilingual-e5-base model kartı](https://huggingface.co/intfloat/multilingual-e5-base)
- [MTEB makalesi](https://arxiv.org/abs/2210.07316) · [MMTEB](https://arxiv.org/abs/2502.13595)
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md)
- [RAGTurk](https://arxiv.org/abs/2602.03652)
