# Uzun bağlam ve RAG

## Tek cümlelik tanım

Uzun bağlam yaklaşımı, erişim için ayrı bir arama katmanı kullanmadan belgenin tamamını sayfa etiketleriyle modele verip doğrudan sıralama ve cevap ister; RAG ise bağlam penceresini küçük bir kanıt alt kümesiyle sınırlar.

## Nasıl çalışır

1. Belgenin tamamı fiziksel sayfa numaralarıyla `[Sayfa n]` etiketleri kullanılarak modele verilir.
2. Model, belgeyi okuyup ilgili sayfaları 1 tabanlı, benzersiz ve en fazla 10 sıralı olacak biçimde sıralar.
3. Bağlamın gerçekten sığdığı doğrulanır; sığmayan belge özetlenmez, kapsam oranı ve uygulanabilirlik açıkça raporlanır.
4. Sıralamanın ilk beş sayfası ortak cevap aşamasına geçer.
5. Bağlam ve çağrı maliyetleri diğer sistemlerden ayrı bir referans kategorisinde kaydedilir.

## Şekil talebi

<!-- ŞEKİL: uzun-baglam-vs-rag — İki yarış pisti: üstte "K2: tam belge [Sayfa 1]...[Sayfa N] → LLM → sıralama" uzun şerit; altta "RAG: arama → ilk 5 sayfa → LLM" kısa şerit; sağda "bağlam penceresi" ölçek çubuğu ve "sığmazsa özetleme yok, kapsam raporlanır" notu. -->

## Ne zaman işe yarar, ne zaman yaramaz

- **İşe yarar:** Belge bağlama sığdığında ve kanıtın farklı sayfalara dağıldığı çoklu kanıt sorularında arama hatasını tamamen ortadan kaldırmak için; güçlü bir referans üst sınır olarak.
- **İşe yaramaz:** Belge bağlam penceresini aştığında uygulanamaz veya kapsam düşer. Uzun bağlamda model ilk/orta/son konum yanlılığı gösterebilir, gecikme ve token maliyeti yüksektir. Küçük belgelerde bile arama tabanlı RAG'den her zaman daha doğru olacağı garanti değildir.

## DocBenchTR'de sonucu

{{SONUÇ}}

v1'de sistem 18 K2: Uzun bağlam, ayrı bir referans kategorisidir (Brief §5). Başlangıç bağlamı 65.536 token ve çağrı başına en çok 4.096 çıkıştır; K2 için gerçek çalışabilir üst sınır ayrıca ölçülür ve sınır istisnası açıkça belirtilir. K2 ana Holm ailesine ve karşılaştırılabilir sistemler sıralamasına katılmaz; uygulanabilirlik ve kapsama oranı gösterilir.

## Kaynaklar

- DocBenchTR v1 Uygulama Brief'i — §4–6
- DocBenchTR v1 Denetim Raporu — Ö19, Ö20
- [Qwen/Qwen3.5-9B model kartı](https://huggingface.co/Qwen/Qwen3.5-9B)
- [vLLM tarifi — Qwen/Qwen3.5-9B](https://recipes.vllm.ai/Qwen/Qwen3.5-9B)
- [XL-DocBench](https://officeintelligence.github.io/xl-docbench/) (uzun bağlam karşılaştırması için ilgili çalışma)
