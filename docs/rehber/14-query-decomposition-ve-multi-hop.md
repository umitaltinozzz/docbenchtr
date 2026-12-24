# Query decomposition ve multi-hop RAG

## Tek cümlelik tanım

Query decomposition, bileşik soruyu daha basit alt sorulara ayırır; multi-hop RAG bu alt soruları sırayla erişerek ara cevapları sonraki adıma taşır ve farklı sayfalardaki kanıtları birleştirir.

## Nasıl çalışır

1. Omurga LLM, soruyu sıralı alt sorulara böler ve önceki ara cevaplara bağımlılıkları belirler.
2. İlk alt soru Hybrid erişimle aranır; getirilen sayfalardan kısa bir ara cevap çıkarılır.
3. Ara cevap sonraki alt sorunun girdisine eklenir ve erişim yinelenir.
4. En fazla 3 adım sonunda adımların sayfa listeleri RRF ile birleştirilir.
5. Her adımın ara cevabı, kullanılan sayfalar ve nihai sıralama ayrı kaydedilir; tüm çağrılar ortak bütçeye sayılır.

## Şekil talebi

<!-- ŞEKİL: multi-hop — Solda "Bileşik soru" kutusu → "Alt soru 1" → "Alt soru 2" → "Alt soru 3" zinciri; her alt sorunun yanında "Hybrid arama → sayfalar → ara cevap" kutusu; ara cevaptan bir sonraki alt soruya geri besleme oku; altta "RRF → nihai sıralama". -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Cevabın birden fazla bölüme veya maddeye dağıldığı, bir alt sonucun diğerini gerektirdiği "bölümler arası" sorularda; özellikle çoklu kanıt gruplarında.
- **İşe yaramaz:** Tek adımda bulunabilecek basit sorularda ek çağrı maliyeti ve hata yayma riski taşır. İlk hop yanlış ara cevap üretirse sonraki adımlar bu hatayı sürdürür. 3 adım sınırı daha derin zincirleri kaçırabilir.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 9 Multi-hop RAG, soruyu alt sorulara ayırıp sırayla erişir, ara cevapları taşır; en fazla 3 adım ve RRF kullanır (Brief §5). "Sorgu dönüşümü" ekseninde query decomposition seçeneği olarak da ölçülür. Çoklu kanıt gerektiren sorularda Complete@5/10 ve grup duyarlı nDCG@10 kırılımı ayrıca izlenir.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §5–6
- DocBenchTR v1 Denetim Raporu — Ö20
- [MultiHop-RAG](https://arxiv.org/abs/2401.15391) · [kod](https://github.com/yixuantt/MultiHop-RAG)
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (query_transformations)
