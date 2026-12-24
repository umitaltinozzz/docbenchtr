# Vektörsüz RAG: PageIndex neden embedding kullanmaz?

## Tek cümlelik tanım

PageIndex, belgeyi başlık, özet ve sayfa aralıkları taşıyan hiyerarşik bir ağaca dönüştürüp erişimi vektör benzerliği yerine LLM'in ağaç üzerinde akıl yürütmesiyle yapan vektörsüz bir RAG yöntemidir.

## Nasıl çalışır

1. Belgenin başlık ve bölüm iskeleti kendi düzeninden çıkarılır.
2. Omurga LLM düğüm özetlerini yazar ve ağacı iyileştirir; çıktı sayfa aralıkları taşır.
3. **Tree Search:** LLM ağaç üzerinde gezinerek ilgili düğümleri ve nihai sayfaları seçer.
4. **Ajan:** LLM'in ağaç görüntüleme ve sayfa okuma araçlarıyla dolaşır; keşif sırası ile nihai kanıt sıralaması ayrı tutulur.
5. Seçilen sayfalar fiziksel sayfa numarasıyla döndürülür; taranmış belgelerde metin OCR/çıkarım katmanından gelir.

## Şekil talebi

<!-- ŞEKİL: pageindex-agaci — Ortada kök düğümden dallanan, her düğümde "başlık + özet + sayfa aralığı" yazan ağaç; yanan bir yol boyunca "LLM akıl yürütme" göz simgesi; yaprakta "seçilen sayfalar" kutusu; yanda "vektör yok" etiketi. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Belgenin bölüm yapısı güçlüyse ve "hangi bölümde olabilir?" sorusu akıl yürütmeyle daraltılabiliyorsa; benzer ama ilgisiz parçaların getirildiği durumlarda.
- **İşe yaramaz:** Ağaç tümüyle bağlama sığmıyorsa gezinme sınırı ve özet uzunluğu kaliteyi belirler. Düz metin veya zayıf başlıklı belgelerde ağaç bilgi kaybeder. Taranmış belgelerde açık kaynak yerel sürüm doğrudan çalışmaz; bulut sürümü maliyet ve onay gerektirir. LLM çağrıları yavaş ve pahalıdır.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de iki sistem bu aileyi temsil eder: 11 PageIndex LLM Tree Search ve 12 PageIndex ajanı (Brief §5). İkisi de v0'dan uyarlanır; ağaç omurgayla kurulur, düğüm özet uzunluğu ve gezinme sınırı sabitlenir. Ajanın keşif sırası nihai sıralama sayılmaz; en fazla 10 benzersiz geçerli sayfa döndürülür ve ortak bütçeye tabidir.

## Kaynaklar

- [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex)
- DocBenchTR v1 Uygulama Brief'i — §5
- DocBenchTR v1 Denetim Raporu — Ö20
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md)
