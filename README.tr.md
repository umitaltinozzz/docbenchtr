<div align="center">

# DocBenchTR

### Doğru sayfayı hangi RAG yöntemi buluyor?

Uzun ve gerçek Türkçe PDF'lerde, **3.866 sayfa** üzerinde **21 arama yönteminin** açık karşılaştırması.

  <a href="https://github.com/umitaltinozzz/docbenchtr/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/umitaltinozzz/docbenchtr/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://umitaltinozzz.github.io/docbenchtr/"><img alt="Live site" src="https://img.shields.io/badge/live_site-open-1d5fd0"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/code-MIT-0f2138"></a>
  <a href="pyproject.toml"><img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-1d5fd0"></a>

**[Etkileşimli sonuçları aç](https://umitaltinozzz.github.io/docbenchtr/)** &nbsp;|&nbsp; [English README](README.md) &nbsp;|&nbsp; [RAG rehberi, 28 konu](https://umitaltinozzz.github.io/docbenchtr/rehber.html) &nbsp;|&nbsp; [Nasıl ölçtük](https://umitaltinozzz.github.io/docbenchtr/nasil-olctuk.html)

<a href="https://umitaltinozzz.github.io/docbenchtr/"><img src="docs/assets/search.gif" alt="3.866 sayfa 20 belgeye diziliyor, beşi seçiliyor ve birindeki kanıt işaretleniyor" width="880"></a>

</div>

GraphRAG mı, RAPTOR mı, PageIndex mi, ajan mı, yoksa düz hybrid arama mı? RAG karşılaştırmalarının çoğu İngilizce ve kısa metinlerle yapılıyor. DocBenchTR bu yöntemleri Türkçe kanun, bütçe, sağlık kılavuzu, akademik metin ve şartnamelerde, aynı sorular ve aynı puanlamayla yan yana koyuyor.

## Ne bulduk?

- **Basit hybrid arama birinci oldu.** BM25 ile vektör aramasının birleşimi, soruların **%90,1**'inde kanıtı ilk 5 sayfaya getirdi. Denediğimiz bütün ağaç, graf ve ajan yöntemlerini geçti.
- **En iyi ek cross-encoder.** Hybrid sonuçlarını küçük ve özel bir modelle yeniden sıralamak Recall@5'i **90,1'den 94,5'e** çıkardı. Aynı işi büyük dil modeline (Qwen3.5 9B) yaptırmak 77,2'ye düşürdü; düşüşün çoğu modelin geçersiz liste verdiği sorulardan geldi. Bu, aşağıdaki 8. satırdan ayrı bir koşu (RRF sabiti 60 yerine 30). Cross-encoder bir teknik deneyi olduğu için sıralamada yok.
- **Daha çok token, daha iyi sonuç getirmedi.** PageIndex ağaç araması soru başına yaklaşık 25.800 giriş tokenı kullanıp %68,3'te kaldı. Hybrid yaklaşık 5.000 token kullandı.
- **Tablo ve görselde durum farklı.** Gemini Embedding 2 genelde 10. sırada ama tablo ve görsel sorularında %83,8 ile önde (40 soru).

## Sıralama

<a href="https://umitaltinozzz.github.io/docbenchtr/siralama.html"><img src="docs/assets/leaderboard.png" alt="21 yöntemin Recall@5 grafiği"></a>

<details open>
<summary><b>21 yöntemin hepsi</b></summary>

| # | Yöntem | Aile | Recall@5 % | Tam puanlı cevap % |
|--:|---|---|--:|--:|
| 1 | [**Hybrid RRF**](https://umitaltinozzz.github.io/docbenchtr/yontem/5.html) | Klasik | **90,1** | 89,9 |
| 2 | [**Multi-hop**](https://umitaltinozzz.github.io/docbenchtr/yontem/9.html) | Hybrid + LLM | **89,1** | 88,3 |
| 3 | [**Multi-query**](https://umitaltinozzz.github.io/docbenchtr/yontem/8.html) | Hybrid + LLM | **88,7** | 88,2 |
| 4 | [Contextual](https://umitaltinozzz.github.io/docbenchtr/yontem/7.html) | Hybrid + LLM | 87,2 | 88,0 |
| 5 | [BM25 + kök](https://umitaltinozzz.github.io/docbenchtr/yontem/2.html) | Klasik | 85,5 | 84,1 |
| 6 | [Dense E5](https://umitaltinozzz.github.io/docbenchtr/yontem/4.html) | Klasik | 82,0 | 84,3 |
| 7 | [BM25](https://umitaltinozzz.github.io/docbenchtr/yontem/1.html) | Klasik | 81,2 | 83,6 |
| 8 | [Hybrid + LLM rerank](https://umitaltinozzz.github.io/docbenchtr/yontem/6.html) | Hybrid + LLM | 74,8 | 76,3 |
| 9 | [RAPTOR †](https://umitaltinozzz.github.io/docbenchtr/yontem/10.html) | Ağaç | 74,2 | 75,7 |
| 10 | [Gemini Embedding 2](https://umitaltinozzz.github.io/docbenchtr/yontem/21.html) | Çok kipli | 71,6 | 75,4 |
| 11 | [PageIndex ağaç](https://umitaltinozzz.github.io/docbenchtr/yontem/p11.html) | Ağaç, vektörsüz | 68,3 | 68,8 |
| 12 | [Hybrid ajan](https://umitaltinozzz.github.io/docbenchtr/yontem/17.html) | Ajan | 67,0 | 75,1 |
| 13 | [Corrective †](https://umitaltinozzz.github.io/docbenchtr/yontem/16.html) | Öz denetim | 67,0 | 69,3 |
| 14 | [ColQwen2](https://umitaltinozzz.github.io/docbenchtr/yontem/19.html) | Görsel | 63,4 | 68,4 |
| 15 | [Self-reflective †](https://umitaltinozzz.github.io/docbenchtr/yontem/15.html) | Öz denetim | 56,5 | 61,8 |
| 16 | [LightRAG †](https://umitaltinozzz.github.io/docbenchtr/yontem/14.html) | Graf | 54,7 | 65,7 |
| 17 | [PageIndex ajan](https://umitaltinozzz.github.io/docbenchtr/yontem/p12.html) | Ağaç, vektörsüz | 46,2 | 53,6 |
| 18 | [GraphRAG †](https://umitaltinozzz.github.io/docbenchtr/yontem/13.html) | Graf | 29,3 | 41,6 |
| 19 | [Başlık ağacı †](https://umitaltinozzz.github.io/docbenchtr/yontem/11.html) | Ağaç | 19,5 | 29,8 |
| 20 | [Başlık ajanı †](https://umitaltinozzz.github.io/docbenchtr/yontem/12.html) | Ajan | 15,4 | 23,4 |
| 21 | [Grep ajanı](https://umitaltinozzz.github.io/docbenchtr/yontem/3.html) | Ajan | 3,4 | 6,7 |

</details>

642 cevaplanabilir test sorusu. Kalın yazılan ilk üç yöntemin arasındaki fark istatistiksel olarak anlamlı değil. † Özgün yazılım değil, fikrin bizim uyarlamamız. Cevap puanını otomatik bir hakem veriyor ve biraz cömert davranıyor; asıl ölçü Recall@5. Grep ve başlık ajanı 642 sorunun 524 ve 366'sında hiç sayfa vermedi; çoğunda, kendilerine söylenmeyen sekiz çağrılık sınır doldu. Bu yüzden puanları kurulumumuzu da ölçüyor ([`donus.csv`](results/v1/tables/donus.csv)). Güven aralıkları ve p değerleri [`ana.csv`](results/v1/tables/ana.csv) dosyasında.

## Yöntemler nasıl çalışıyor?

Her yöntemin hareketli şeması, soru türüne ve alana göre sonucu ve özgün sürümden farkı kendi sayfasında.

<a href="https://umitaltinozzz.github.io/docbenchtr/yontemler.html"><img src="docs/assets/hybrid-flow.gif" alt="Hybrid aramanın hareketli akış şeması" width="880"></a>

## Kapsam

| | |
|---|---|
| Belgeler | 20 Türkçe PDF, 3.866 sayfa. Hukuk, finans, eğitim, sağlık ve mühendislikten dörder belge |
| Sorular | Toplam 750: 75'i ayar, 675'i son test için (642 cevaplanabilir, 33 cevapsız) |
| Ana ölçü | Kanıt sayfası grupları üzerinden Recall@5 |
| İstatistik | Belge düzeyinde güven aralığı, eşleştirilmiş kesin test, Holm düzeltmesi |
| Cevap modeli | Bütün yöntemlerde Qwen3.5 9B, hakem Granite 3.3 8B |
| Ölçek | 14.175 uçtan uca test, 229 milyon token, 46 saatten fazla A100 |
| Anotasyon ve hakem | 1.500 bağımsız anotasyon (iki model, 750'şer soru), hakem modelin puanladığı 15.596 cevap |
| İnsan kontrolü | Bir insanın incelediği 100 soru ve 100 cevap |

Test soruları ve cevap etiketleri yayınlanmıyor. Belgelerin bağlantıları ve SHA-256 özetleri [`sources.json`](data/v1/sources.json) dosyasında.

**Unutma:** 20 belge sınırlı bir örnek, yöntemlere hangi belgede arayacakları söylendi ve sonuçlar bu modeller ile ayarlar için geçerli. [Bildiğimiz sorunlar ve yol haritası](https://umitaltinozzz.github.io/docbenchtr/yol-haritasi.html).

Kurulum ve klasör yapısı [İngilizce README](README.md#quick-start) içinde. Hata bulduysan ya da yöntem önermek istiyorsan [konu aç](https://github.com/umitaltinozzz/docbenchtr/issues). İşine yaradıysa yıldız vermen projenin bulunmasına yardım eder.

Kod [MIT lisanslı](LICENSE). Kaynak belgeler kendi koşullarına tabi.
