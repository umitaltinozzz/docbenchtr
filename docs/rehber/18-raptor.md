# RAPTOR

## Tek cümlelik tanım

RAPTOR, belge parçalarını anlamca kümeleyip her kümeyi özetleyerek özyinelemeli bir ağaç kurar ve aramayı hem yaprak parçalar hem üst düzey özet düğümleri üzerinde yapar.

## Nasıl çalışır

1. Belge parçaları gömme modeliyle vektörleştirilir ve kümelenir.
2. Omurga LLM her kümenin özetini yazar; özet düğümleri bir üst katmana yerleştirilir.
3. Üst katman düğümleri yeniden kümelenip özetlenir; bu işlem ağaç köküne kadar yinelenir.
4. Her düğüm kaynak yaprak parçaları, fiziksel sayfalar ve PDF hash'iyle izlenir.
5. Sorguda ağacın seçilen katmanlarından veya tüm düğümlerden benzerlik araması yapılır; seçilen düğümler kaynak sayfalarına çevrilir.

## Şekil talebi

<!-- ŞEKİL: raptor-agaci — Altta yatay "yaprak parçalar" sırası; üstte kümelenmiş orta düğümler ve en üstte kök özet; her düğümden alttaki kaynak yapraklara ince "kaynak izi" okları. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Uzun belgelerde özet gerektiren, farklı bölümlere yayılmış temaları yakalamak için; hem ayrıntı hem genel bakış sorularını tek yapıda erişmek istediğinde.
- **İşe yaramaz:** İndeksleme için çok sayıda özet çağrısı maliyetlidir. Üst düğüm özeti aykırı yorum içerirse yanlış sayfaya götürür; geniş bir düğümün bütün kapsamı doğrudan isabet sayılmamalıdır. Kaynak yaprak izi tutulmazsa kanıt doğrulanamaz.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 10 RAPTOR resmi `parthsarthi03/raptor` paketiyle, omurga LLM ve E5'e bağlanarak uygulanır (Brief §5). Her özet düğümünün kaynak yaprak → sayfa → PDF hash zinciri saklanır (Denetim Ö21). Ağaç düğümü geniş bir aralığa denk geliyorsa yalnız kaynak yapraklar puanlanır; aralık genişletme kuralı ayrıca raporlanır.

## Kaynaklar

- [parthsarthi03/raptor](https://github.com/parthsarthi03/raptor)
- DocBenchTR v1 Uygulama Brief'i — §5
- DocBenchTR v1 Denetim Raporu — Ö21
- [NirDiamant/RAG_Techniques — README](https://github.com/NirDiamant/RAG_Techniques/blob/main/README.md) (raptor, hierarchical_indices)
