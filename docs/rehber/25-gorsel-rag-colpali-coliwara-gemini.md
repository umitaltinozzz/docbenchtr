# Görsel RAG: ColPali, ColQwen2, ColiVara, Gemini Embedding

## Tek cümlelik tanım

Görsel RAG, belge sayfalarını metne çevirmeden doğrudan sayfa görüntüsü üzerinden çok-vektörlü ya da çok kipli gömmelerle arayan ve sayfa sıralayan yaklaşımlardır.

## Nasıl çalışır

1. Her PDF sayfası sabit DPI ve piksel sınırıyla görüntüye çevrilir.
2. **ColQwen2/ColPali:** Görüntü, görsel-dil modelinin yamalarından çok-vektörlü temsil üretir; sorguyla ColBERT tarzı late-interaction ve MaxSim ile eşleştirilir.
3. **ColiVara:** ColQwen2 tabanlı bir servis olarak sayfaları görüntü olarak saklar, arar ve getirir; Docker kurulumunda web, Gotenberg, pgvector ve ayrı ColiVarE gömme servisi bulunur.
4. **Gemini Embedding:** Sayfa görüntüsü/metni harici çok kipli gömme modeline gönderilir ve vektör benzerliğiyle sıralanır.
5. Sayfa skorları fiziksel sayfa numaralarına çevrilir; ortak görüntülü cevap koşulu metinden çözülemeyen görsel sorular için ayrıca hesaplanır.

## Şekil talebi

<!-- ŞEKİL: gorsel-rag — Solda "PDF sayfa görüntüsü" kutusu; ortada üç dal: "ColQwen2 → çok-vektörlü MaxSim", "ColiVara servisi (ColiVarE + pgvector)", "Gemini Embedding 2 (harici API)"; sağda "Sayfa sıralaması" ve yanında "ortak görüntülü cevap" kutusu. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Taranmış, tablolu, grafikli veya OCR'ın bozduğu sayfalarda; görsel düzen ve şekil ilişkisi metinden kaybolduğunda.
- **İşe yaramaz:** Görüntü çözünürlüğü düşükse veya DPI/piksel sınırı tutarsızsa skorlar değişir. Çok-vektörlü temsiller depolama ve hesaplama maliyetini artırır. ColiVara'nın lisansı (FSL-1.1-Apache-2.0) ticari rakip kullanımı sınırlar; harici API maliyet ve onay gerektirir.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de üç sistem bu aileyi temsil eder (Brief §5): 19 ColQwen2 (`colpali`/Sentence Transformers MultiVectorEncoder, sabit DPI, piksel sınırı ve MaxSim), 20 ColiVara (servis farkı; aynı temel modeli kullanıyorsa model değil pipeline farkıdır; Docker kurulamazsa gerekçe yazılır), 21 Gemini Embedding 2 (harici servis; model sürümü, tarih, girdi biçimi ve fiyat kaydedilir; maliyet tahminiyle Ümit'in açık onayı gerekir). Kurulamayan satırlar `not_available`/`not_funded` olarak ayrılır.

## Kaynaklar

- [illuin-tech/colpali](https://github.com/illuin-tech/colpali)
- [tjmlabs/ColiVara](https://github.com/tjmlabs/ColiVara)
- [ViDoRe / ColPali makalesi](https://arxiv.org/abs/2407.01449)
- DocBenchTR araştırma notu — Yöntem repoları §2.2
- DocBenchTR v1 Denetim Raporu — Ö20
