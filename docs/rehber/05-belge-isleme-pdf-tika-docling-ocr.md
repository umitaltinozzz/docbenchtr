# Belge işleme: PDF metin çıkarımı, Tika, Docling, OCR

## Tek cümlelik tanım

Belge işleme, PDF sayfalarındaki metni, tabloyu ve düzeni OCR ya da ayrıştırıcı araçlarla aranabilir sayfa metnine dönüştürme adımıdır.

## Nasıl çalışır

1. PDF fiziksel sayfa sayısıyla açılır; boş ve taranmış sayfalar dahil hiçbir sayfa düşürülmez.
2. Metin katmanı bulunan sayfalarda sabit çıkarıcı (`pdftotext -layout` veya seçilen ayrıştırıcı) çalıştırılır.
3. Metin katmanı olmayan sayfalarda sayfa görüntüsü OCR motoruna verilir ve metin katmanıyla birleştirilir.
4. Tablo, başlık ve okuma sırası bilgisi mümkün olduğunca korunur.
5. Çıktı fiziksel sayfa numarasıyla kaydedilir; aynı sayfa görüntüsü görsel sistemlere ve ortak cevap aşamasına da kaynak olur.

## Şekil talebi

<!-- ŞEKİL: belge-cikarim — Solda "PDF" kutusu; orta üstte "Metin katmanı var mı?" karar elması; üst dalda "pdftotext / Tika / Docling", alt dalda "Sayfa görüntüsü → Tesseract / PaddleOCR / olmOCR"; sağda "Sayfa metni + fiziksel sayfa no" kutusu. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Metin katmanı güvenilir olan dijital PDF'lerde hızlı çıkarım; taranmış belgelerde OCR; tablo ve başlık yapısı önemliyse düzen farkındalıklı ayrıştırıcılarda.
- **İşe yaramaz:** OCR kalitesi düşükse hatalı metin sonraki tüm aramaları bozar. VLM tabanlı OCR başlık/altbilgiyi temizlerken hukuki künye veya tarih gibi bilgileri silebilir; ham ve temizlenmiş çıktı ayrı saklanmalıdır.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de "Metin çıkarımı" ekseni altı sabit konfigürasyonu karşılaştırır (Brief §6): `pdftotext_ocr_base` (taban), `tika`, `docling`, `tesseract`, `paddleocr`, `olmocr`. Taranmış sayfalarda yalnız OCR seçenekleri karşılaştırılır ve sayfa kaybı ayrıca raporlanır. OCRTurk bulguları Türkçe OCR seçenekleri için bağlamsal kanıttır, DocBenchTR sonucu değildir.

## Kaynaklar

- [OCRTurk](https://arxiv.org/abs/2602.03693) · [kod](https://github.com/metunlp/ocrturk)
- [Docling](https://github.com/docling-project/docling)
- [Apache Tika](https://github.com/apache/tika)
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) · [Türkçe dil verisi](https://github.com/tesseract-ocr/tessdata/blob/main/tur.traineddata)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [olmOCR](https://github.com/allenai/olmocr)
