# Self-RAG

## Tek cümlelik tanım

Self-RAG, modelin erişim gerekip gerekmediğine, getirilen parçaların ilgili ve destekleyici olup olmadığına ve cevabın yararlılığına kendi yansıma adımlarıyla karar verdiği uyarlanabilir bir RAG yaklaşımıdır.

## Nasıl çalışır

1. **Retrieve kararı:** Model soruyu görüp ek erişim gerekip gerekmediğine karar verir.
2. **IsRelevant:** Getirilen her aday sayfa/parça sorguyla ilgili mi diye değerlendirilir; ilgisizler elenir.
3. **IsSupported:** Seçilen kanıtın taslak cevabı gerçekten destekleyip desteklemediği denetlenir.
4. **IsUseful:** Taslak cevabın yararlılığı puanlanır; gerekirse arama veya üretim yinelenir.
5. Nihai fiziksel sayfa sıralaması ve iz kaydı döndürülür; tüm çağrılar ortak bütçeye sayılır.

## Şekil talebi

<!-- ŞEKİL: self-rag — Ortada "Soru" kutusu; sağa "Retrieve? → Arama" dalı; altta sırayla "IsRelevant" ve "IsSupported / IsUseful" karar kutuları; "hayır" okları geri dönüp yeniden arama veya üretime gider, "evet" oku nihai sıralamaya. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Getirilen kanıtın gürültülü olduğu ve cevabın kanıta bağlılığının önemli olduğu durumlarda; gereksiz erişimi atlayarak bazı sorgularda maliyet tasarrufu sağlayabilir.
- **İşe yaramaz:** Her yansıma adımı ek LLM çağrısı ve token tüketir; bütçe altında çağrı sayısı hızla tükenebilir. Yanlış "ilgili" kararı yanlış kanıtı sürdürür. Orijinal yöntemin eğitilmiş yansıma davranışı olmadan istemli kararlar güvenilirlik kaybeder.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 15 "Prompted Self-Reflective RAG (Self-RAG-inspired)" olarak adlandırılır: orijinal Self-RAG'in eğitilmiş özel yansıma token'ları ve Llama2 tabanlı modeli yoktur; bunun yerine Qwen3.5-9B omurgası istemle yansıma yapar. Bu bir sapmadır ve `SAPMALAR.md` ile Denetim Ö20'de kaydedilir. Ortak bütçe ve 10 sayfa sınırı geçerlidir.

## Kaynaklar

- [AkariAsai/self-rag](https://github.com/AkariAsai/self-rag)
- [Self-RAG makalesi](https://arxiv.org/abs/2310.11511)
- DocBenchTR v1 Uygulama Brief'i — §5, §5.1
- DocBenchTR v1 Denetim Raporu — Ö20
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (self_rag)
