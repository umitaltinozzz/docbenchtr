# Contextual Retrieval

## Tek cümlelik tanım

Contextual Retrieval, her parçanın başına belgenin bütünündeki yerini açıklayan kısa bir bağlam ekleyip bu zenginleştirilmiş parçayı hem sözcüksel hem yoğun indekse yazma yöntemidir.

## Nasıl çalışır

1. Belge sayfaları yapı farkındalıklı biçimde parçalara bölünür.
2. Omurga LLM, her parça için belgedeki bölüm ve konumunu özetleyen kısa bir bağlam açıklaması üretir.
3. Açıklama parça metninin başına eklenir.
4. Zenginleştirilmiş parça hem BM25 hem Dense dizinine yazılır.
5. Sorguda Hybrid (RRF) araması yapılır ve sayfa sıralaması üretilir.

## Şekil talebi

<!-- ŞEKİL: contextual-retrieval — Üstte "Belge + bölüm bağlamı" kutusu ve altta tek bir "Parça" kutusu; ikisinden oklar "LLM: kısa bağlam açıklaması" kutusuna; çıkan açıklamanın parçanın başına eklenmesi; sağda "Zenginleştirilmiş parça → BM25 ve Dense dizini → Hybrid RRF". -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Parçalar tek başına belirsiz kaldığında (ör. "Bu oran %15'tir" gibi atıflar) ve bağlam eklenmesi sözcüksel eşleşmeyi de güçlendirecekse; uzun hukuki ve teknik belgelerde.
- **İşe yaramaz:** İndeksleme sırasında her parça için LLM çağrısı ciddi ilk maliyet üretir. Açıklama halüsinasyon içerirse yanlış terimler indekse girer. Parça zaten kendi kendine yeterliyse kazanç sınırlıdır.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 7 Contextual Retrieval, bağlam açıklamasını hem BM25 hem Dense girdisine katar (Brief §5). Uzun belgede tüm metin bağlama sığmadığından bölüm temelli uyarlama kullanılır ve kapsamı Denetim Ö20 uyarınca kaydedilir; bu orijinal tariften bir sapmadır. Sonuçlar Hybrid tabanına göre Δ ve indeks maliyetiyle raporlanır.

## Kaynaklar

- [Anthropic — Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval)
- DocBenchTR v1 Uygulama Brief'i — §5–6
- DocBenchTR v1 Denetim Raporu — Ö20
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (contextual_chunk_headers)
