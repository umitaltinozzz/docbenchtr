# Metadata ve metadata filtreleme

## Tek cümlelik tanım

Metadata, belge sayfasına ve parçasına bağlı yapısal bilgidir; metadata filtreleme ise sorgudan çıkarılan alan, bölüm, madde veya tarih koşuluyla adayları arama öncesi ya da sonrası daraltma işlemidir.

## Nasıl çalışır

1. Her sayfa için belge kimliği, alan, bölüm yolu, sayfa numarası, tablo/şekil/tarama bayrakları ve başlık yoğunluğu kaydedilir.
2. Parçalar üst bölüm yolunu ve gerekiyorsa madde veya şekil numarasını miras alır.
3. Sorgudaki açık ya da örtük yapısal etiketler (ör. belirli bir madde veya bölüm) ayrıştırılır.
4. Filtre adaylara uygulanır; kalan adaylar skorlanır ve sıralanır.
5. Elenen aday sayısı, doğru sayfanın elenip elenmediği ve filtresiz duruma göre fark raporlanır.

## Şekil talebi

<!-- ŞEKİL: metadata-filtresi — Solda "Sorgu" kutusundan çıkan "madde 12 / bölüm 3" etiketi; ortada "Metadata filtreli aday havuzu" ile "Tüm adaylar" yan yana; sağda "Sıralama" kutusu; elenen adaylar kırmızı çarpıyla. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Çok belgeli koleksiyonda alan/tarih sınırı gerektiğinde; sorgu madde, bölüm veya şekil numarası içerdiğinde aday havuzunu küçültmek için.
- **İşe yaramaz:** Belge zaten biliniyorsa alan filtresi genellikle etkisizdir. Sorgu yanlış etiket çıkarırsa doğru sayfa elenir ve geri dönüşü olmayan kayıp oluşur. Metadata kalitesiz veya başlık desenleri tutarsızsa filtre güvenilirliği düşer.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de "Metadata filtreleme" ekseni filtre yok (taban) ile belge türü / bölüm / madde numarası filtresini karşılaştırır (Brief §6; Denetim Ö24). Filtre yalnız sorgudan çıkarılır, gold etiketten alınmaz. Tek belgede alan filtresinin etkisiz kontrolü izlenir; aday azalması ve doğru sayfanın elenmesi ölçülür.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §6, §8.1
- DocBenchTR v1 Denetim Raporu — Ö24
- [KDV RAG Benchmark](https://huggingface.co/datasets/dokukoza/kdv-rag-benchmark)
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (multi_faceted_filtering)
