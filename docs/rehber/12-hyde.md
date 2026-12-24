# HyDE

## Tek cümlelik tanım

HyDE (Hypothetical Document Embeddings), soruya cevap verebilecek hayali bir belge pasajı üretip bu pasajın gömme vektörüyle yoğun arama yapma yöntemidir.

## Nasıl çalışır

1. Omurga LLM, kullanıcı sorusuna yönelik kısa ve varsayımsal bir cevap pasajı yazar.
2. Bu hayali pasaj E5 modeliyle `passage:` önekiyle gömülür.
3. Sorgu vektörü yerine hayali pasaj vektörü kullanılarak Qdrant'ta yoğun arama yapılır.
4. BM25 kanalı ise her zaman orijinal kullanıcı sorgusuyla çalıştırılır.
5. Sonuçlar sayfa maksimumuyla birleştirilir ve diğer sistemlerle aynı sıralama arayüzüne yazılır.

## Şekil talebi

<!-- ŞEKİL: hyde — Solda "Soru" kutusu; üstte "LLM → Hayali cevap pasajı" kutusu → "E5 gömme" → "Dense arama"; altta "Orijinal soru"dan doğrudan "BM25 arama"ya giden ok; iki arama sonucu sağda "Sayfa sıralaması"nda birleşir. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Kısa soruların belge diliyle sözcüksel örtüşmesi zayıf olduğunda; yoğun erişimde soru-cevap asimetrisini azaltmak için.
- **İşe yaramaz:** LLM konu hakkında yanlış içerik uydurursa hayali vektör yanlış sayfalara gider. Ek LLM çağrısı maliyet ve gecikme doğurur; sözcüksel kanalda hayali pasaj kullanılmamalıdır. Birebir terim veya madde numarası aramasında orijinal sorgunun yerini tutmaz.

## DocBenchTR'de sonucu

{{SONUÇ}}

HyDE, "Sorgu dönüşümü" ekseninin bir seçeneğidir (Brief §6, kural 5): hayali pasaj yalnız yoğun aramada, orijinal sorgu BM25'te kullanılır. Çağrı sınırları ortak bütçeye (8 çağrı, 60.000 giriş, 8.192 çıkış token'ı) tabidir. v1'de ayrı bir leaderboard sistemi olarak listelenmez.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §6
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (HyDe_Hypothetical_Document_Embedding)
- [RAGTurk](https://arxiv.org/abs/2602.03652)
- [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base)
