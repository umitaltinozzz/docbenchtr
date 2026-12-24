# Chunking: sabit, yapı farkındalıklı (smart), semantik, small-to-big

## Tek cümlelik tanım

Chunking (parçalama), sayfa metnini erişim ve gömme için daha küçük, sınırları belirli birimlere ayırma işlemidir.

## Nasıl çalışır

1. **Sayfa:** Her fiziksel sayfa tek parça olarak alınır.
2. **Sabit boyut:** Metin 512 tokenlık pencerelere bölünür; pencereler kullanılabilir metnin %15'i kadar örtüşür.
3. **Yapı farkındalıklı (smart):** Başlık, bölüm ve madde numarası gibi yapı sınırları izlenir; yapı yoksa sabit pencereye düşülür.
4. **Semantik:** Ardışık cümlelerin gömme benzerliğindeki kırılmalar parça sınırı sayılır.
5. **Small-to-big:** Küçük parçayla aranır, eşleşen parçanın üst bölümü veya çevresi kanıt olarak getirilir. Her parça kaynak sayfaya ve üst bölüm yoluna bağlanır.

## Şekil talebi

<!-- ŞEKİL: parcalama-yontemleri — Tek bir uzun sayfa şeridi üzerinde dört ayrı renkli bölme deseni: eşit aralıklı "sabit", başlık çizgilerinde kesilen "smart", benzerlik eğrisiyle kesilen "semantik" ve iç içe küçük/üst kutu gösteren "small-to-big". -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Yapılı mevzuat ve raporlarda madde/bölüm bazlı arama; uzun sayfalarda token sınırını aşmamak için sabit pencere; bağlamı koruyup kısa parçayla arama gerektiğinde small-to-big.
- **İşe yaramaz:** Yapı yoksa smart yöntem sabit pencereye düşer ve oranı bildirilmelidir. Çok küçük parçalar bağlamı koparır, aşırı örtüşme aynı kanıtı tekrar getirir. Semantik parçalama ek hesaplama maliyeti getirir ve dil/model seçimine duyarlıdır.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de "Parçalama" ekseni sabit Hybrid tabanı üzerinde beş seçeneği karşılaştırır (Brief §6). Sayfa sınırında yapraklar ayrılır, E5 tokenizer'ında 512 token sınırı öneklerle birlikte uygulanır ve parça skorları sayfa maksimumuyla sayfaya çevrilir (K2, K3). Small-to-big'de erişilen ve sağlanan sayfalar ayrı kaydedilir.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §6
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (choose_chunk_size, semantic_chunking, context_enrichment_window_around_chunk)
- [RAGTurk](https://arxiv.org/abs/2602.03652)
- [Turkish Official Gazette hybrid RAG](https://www.mdpi.com/2076-3417/16/21/10554)
