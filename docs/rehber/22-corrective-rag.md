# Corrective RAG

## Tek cümlelik tanım

Corrective RAG (CRAG), getirilen kanıtın kalitesini değerlendirip doğru, yanlış veya belirsiz olarak sınıflandıran ve gerektiğinde erişimi düzelten bir yaklaşımdır.

## Nasıl çalışır

1. Sorguyla ilk erişim yapılır ve aday sayfalar getirilir.
2. Bir değerlendirici her adayı doğru, yanlış veya belirsiz olarak sınıflandırır.
3. **Doğru:** Kanıt parçalara ayrılıp ilgili olanlar yeniden birleştirilerek bağlam kurulur.
4. **Yanlış/Belirsiz:** Erişim genişletilir ya da yeniden aranır; orijinal CRAG'de bu adım web aramasıdır.
5. Düzeltilmiş kanıtla nihai sayfa sıralaması ve cevap üretilir; tüm çağrılar ortak bütçeye sayılır.

## Şekil talebi

<!-- ŞEKİL: corrective-rag — Solda "Sorgu" → "İlk erişim" → "Değerlendirici" karar kutusu; üç çıkış: "doğru → kanıtı parçala/birleştir", "belirsiz → yeniden ara", "yanlış → genişletilmiş arama"; hepsi sağda "Düzeltilmiş kanıt → sıralama" kutusunda birleşir. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** İlk erişimin gürültülü olduğu ve yetersiz kanıtı fark edip yeniden aramanın değerli olduğu durumlarda; ret veya ek arama kararını kanıta bağlamak istediğinde.
- **İşe yaramaz:** Değerlendirici kendi hatasını üretirse doğru kanıt yanlış diye elenebilir. Ek değerlendirme ve düzeltme çağrıları maliyeti ve gecikmeyi artırır. Kapalı derlemde dış kaynak yoktur; düzeltme yalnız aynı belge içindedir.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 16 "Closed-Corpus Corrective RAG (CRAG-inspired)" olarak adlandırılır. İki sapma vardır: (1) orijinal T5 tabanlı hafif değerlendirici yerine Qwen3.5-9B omurgası istemle karar verir; (2) web araması çıkarılmıştır, düzeltme yalnız belge derlemi içinde yapılır. Sapmalar `SAPMALAR.md` ve Denetim Ö20'de kaydedilir; ortak bütçe geçerlidir.

## Kaynaklar

- [HuskyInSalt/CRAG](https://github.com/HuskyInSalt/CRAG)
- [Corrective RAG makalesi](https://arxiv.org/abs/2401.15884)
- [Meta CRAG benchmark'ı (veri seti)](https://github.com/facebookresearch/CRAG) · [arXiv](https://arxiv.org/abs/2406.04744)
- DocBenchTR v1 Uygulama Brief'i — §5
- DocBenchTR v1 Denetim Raporu — Ö20
