# RAG nedir?

## Tek cümlelik tanım

RAG (Retrieval-Augmented Generation), bir dil modelinin cevap üretmeden önce harici bir belge koleksiyonundan ilgili parçaları getirip bu kanıtla birlikte cevap yazmasını sağlayan yaklaşımdır.

## Nasıl çalışır

1. Belge koleksiyonu metne çıkarılır, parçalara bölünür ve aranabilir bir indekse yazılır.
2. Kullanıcı sorusu aynı temsil biçimine dönüştürülür.
3. Erişim katmanı sözcüksel, yoğun (vektör), grafik veya ajan tabanlı yöntemlerle aday parçaları sıralar.
4. İsteğe bağlı sorgu ve sonuç adımları adayları genişletir, yeniden sıralar veya sıkıştırır.
5. Seçilen kanıt sayfaları modelin bağlamına sayfa etiketleriyle verilir; model yalnız bu kanıta dayalı cevap üretir.

## Şekil talebi

<!-- ŞEKİL: rag-akisi — Solda "Soru" kutusu, ortada "Erişim" ve "İndeks" kutuları, sağda "Kanıt sayfaları" ve "LLM cevabı" kutusu; sorudan erişime, indeksten erişime, erişimden kanıt ve cevaba oklar. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Modelin eğitim verisinde olmayan kurumsal ya da güncel belgelerde, kaynak göstermenin ve sayfa düzeyinde doğrulanabilirliğin önemli olduğu sorularda.
- **İşe yaramaz:** Sorunun cevabı belgede yoksa, belge çıkarımı bozuksa veya yanlış parçalar getiriliyorsa; RAG tek başına doğru cevap garantisi vermez. Çok uzun belgelerde erişim kalitesi ve bağlam bütçesi ayrıca sınırlayıcıdır.

## DocBenchTR'de sonucu

{{SONUÇ}}

DocBenchTR v1'de RAG hattının tamamı 21 sistem ve 7 teknik eksenle ölçülür (Brief §5–6). Ana karşılaştırma fiziksel sayfa düzeyinde grup duyarlı Recall@5'tir; cevap aşaması ortak omurga modeliyle ayrıca değerlendirilir.

## Kaynaklar

- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md)
- [Google Cloud Codelab — Building Agents with Retrieval-Augmented Generation](https://codelabs.developers.google.com/codelabs/production-ready-ai-with-gc/7-advanced-agent-capabilities/building-agents-with-retrieval-augmented-generation?hl=en)
- [Google Cloud — Core concepts of AI agents](https://cloud.google.com/resources/core-concepts-ai-agents)
- DocBenchTR v1 Uygulama Brief'i — §5–6
