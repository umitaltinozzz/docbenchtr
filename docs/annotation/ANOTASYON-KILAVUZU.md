# DocBenchTR v1 — Anotasyon kılavuzu

Kural sürümü 0.6. Veri seti 22 Aralık 2026'da bu kurallarla donduruldu.

Bu kılavuz soruların ve kanıt sayfalarının nasıl etiketlendiğini anlatır. 0.6 kuralları [`KALIBRASYON-06.md`](KALIBRASYON-06.md) dosyasındadır. İki metin çelişirse o dosya geçerlidir. Etiketleyen modellere verilen kısa görev metni [`KOR-ANOTATOR-GOREVI.md`](KOR-ANOTATOR-GOREVI.md) dosyasındadır.

**Sonuçta ne oldu?**

| Konu | Gerçekleşen |
|---|---|
| Kabul edilen soru | 750 (75 dev, 675 test), her alanda 150 |
| Bağımsız etiketleme | İki model, 750'şer soru |
| Tür uyumu | İlk geçerli 646 çiftte Cohen κ 0,688. 0,70 hedefinin biraz altında kaldı. |
| İnsan denetimi | 100 kayıt: 62 kabul, 28 düzeltme, 10 ret |
| Reddedilenler | 10 kaydın hepsi cevapsız soruydu. Kontrol edilip cevapsız olarak tutuldu. |
| Bilinen eksik | Düzeltilen soru metinleri ikinci kez iki modele etiketletilmedi. |

Aşağıdaki kurallar etiketleme sırasında kullanılan talimatlardır. İçindeki hedefler plandır, gerçekleşen değerler yukarıdaki tablodadır.

## 1. Kayıt ve kanıt birimi

Bir soru, sürümü sabitlenmiş **tek bir Türkçe PDF** içindeki bilgiyi sorar. Cevabı destekleyen en küçük yeterli kanıt kümelerini işaretle. PDF'nin ilk sayfası 1'dir. Kapak, boş sayfa ve ekler sayılır. Sayfa üzerine basılmış numarayı kullanma. Dosya kimliğini ve SHA-256 değerini kaynak kaydıyla doğrula.

| Alan | Kural |
|---|---|
| `question_id`, `document_id` | Tür, alan ve sayfa bilgisi taşımayan değişmez soru kimliği ve kayıtlı belge kimliği |
| `original_question`, `question`, `edit_history` | Dokunulmamış taslak, son metin, her sürümde değişen alanlar, gerekçe ve sorumlu |
| `answerable`, `question_type`, `difficulty` | Cevaplanabilirlik, §2'deki tek ana tür, 1 kolay / 2 orta / 3 zor ve kısa gerekçe |
| `evidence_groups` | Her zorunlu bilgi için bir grup. Grup içindeki her alternatif birlikte gereken fiziksel sayfalar kümesidir. |
| `required_claims`, `reference_answer` | Grup kimliklerine bağlı zorunlu iddialar ve bunların tümünü kapsayan örnek cevap |
| `evidence_spans` | Her alternatifin her sayfası için grup ve alternatif bağlantısı, sayfa, metin alıntısı veya görsel bölge ve kaynak konumu |
| `negative_evidence_pages`, `unanswerable_reason` | Yakın fakat yetersiz sayfalar ve eksik bilginin gerekçesi |
| `annotations`, `adjudication`, `human_audit` | Bağımsız ilk kararlar, uyuşmazlık çözümü, varsa gerçek insan kararı. Yapılmamış insan denetimi null kalır. |
| `origin`, `generator_model`, `split` | Kaynak, üretici modeli ve revizyonu, son aşamada dev/test. Kullanılan istem, tohum ve kılavuz sürümü de izlenir. |
| `metadata`, `evaluation_group` | Sürümlü hipotez metadata alanları: `has_proper_name`, `has_date`, `has_article_number`, `paraphrase_level` (0/1/2), `requires_multi_step`, `reasoning_steps` ve belge özellikleriyle birleşen uzunluk/başlık kalitesi/yapısal karmaşıklık. Doğrudan madde numarası içeren soru `control_direct_location` ayrı kontrol grubundadır; ana set kuralı değişmez. Anotatörler bu alanları üretici önerisinden bağımsız `metadata_labels` olarak doldurur (bkz. `docbenchtr/v1/hypotheses/`). |

### 1.1. Birlikte gereken ve eşdeğer sayfalar

Aşağıdaki temsili kayıtta başvuru tarihini 10 veya 80 tek başına kanıtlar. İstisna koşulu için 20 ile 21 birlikte gerekir. 90 aynı koşulu tek başına verir.

```json
{
  "answerable": true,
  "required_claims": [
    {"group_id": "A", "text": "Başvuru 15 Mayıs'ta sona erer."},
    {"group_id": "B", "text": "Belgeli mazerette süre üç gün uzar."}
  ],
  "evidence_groups": [
    {"id": "A", "alternatives": [[10], [80]]},
    {"id": "B", "alternatives": [[20, 21], [90]]}
  ]
}
```

- Her alternatif tek başına kendi grubunu tam desteklemelidir. Yalnızca başlık, içindekiler, anahtar sözcük, başka sayfaya yönlendirme veya eksik alıntı yeterli değildir.
- Eşdeğerlik için kişi/kapsam, tarih, birim, koşul ve istisnayı karşılaştır. Aynı ifadeyi farklı dönem için kullanan bir satır çeldirici olabilir. Bir iddianın iki kopyası ikinci kazanç sağlamaz. Aynı sayfa iki farklı iddiayı karşılayabilir.
- Parça farklı sayfalara taşıyorsa hangi sayfaların birlikte zorunlu olduğunu kontrol et. Birbirinden bağımsız alternatiflerden parçalar birleştirme. Her alternatifi küçültmeyi dene ve gereksiz sayfaları çıkar.
- Örnekte [10, 80] ve [10, 20] birer grubu, [80, 20, 21] ve [80, 90] iki grubu karşılar. Yalnız [20] sıfır grup karşılar. Bu beş örnek ve tek sayfanın iki grubu karşılaması uygulama testlerinden geçmeden toplu anotasyona başlanmaz.
- Beş sayfayı aşan en kısa tam kanıt kümesini ayrıca işaretle. Puanı yükseltmek için zorunlu kanıt silme. Standart qrels yanında grup JSON'unu sakla. Pilotun sayfa → alternatifler sözlüğünü regresyonda tek sayfalı alternatiflere dönüştür, v0 kaydını koru.

### 1.2. Kanıtın yeterliliği

Bir liste soruluyorsa her gerekli öğeyi denetle. İlk bendi içeren alıntı diğer bentleri kanıtlamaz. Tablo için başlık, satır, sütun, birim, dönem ve varsa dipnotu işaretle. Şekil ve formüllerde görsel bölge, gösterge açıklaması ve değişkenleri kaydet. OCR ile PDF çeliştiğinde sayfa görüntüsünü esas al. Okunabilir görsel kanıtı metin eşleşmedi diye reddetme.

## 2. Alan, yapı ve soru türü

**Alan** PDF düzeyindedir. Birincil alanlar hukuk ve mevzuat, sağlık ve tıp, finans ve ekonomi, eğitim ve akademi, mühendislik ve teknolojidir. Örneğin 2547'nin alanı eğitim, ikinci etiketi mevzuattır.

**Yapı** sayfada çok etiketlidir. Hiyerarşik başlık, düz metin, tablo, görsel/şema/formül ve tarama ayrı kaydedilir. Bir tablonun sayfada bulunması cevabın tablo gerektirdiğini göstermez. Ek soru etiketlerinde yeniden ifade, çeldirici, zorunlu tablo, OCR, şekil, sayısal birim ve zorunlu grup sayısını belirt.

**Ana tür** aşağıdaki sırada ilk sağlanan koşuldur. Yan özellikleri kaybetme. Örnek sorular yalnız biçimi gösterir.

| Öncelik ve tür | Karar ölçütü | Örnek |
|---|---|---|
| 1 · `unanswerable` | İlgili ve açık soru, fakat gerekli bilgi verilen sürümde bulunmuyor | Yalnız yıllık toplam yayımlanan bir raporda ilk çeyreğin tutarı nedir? |
| 2 · `table_visual` | Cevap için tablo, grafik, şema veya formülün görsel yapısı zorunlu | Grafikte en büyük düşüş hangi iki dönem arasında? |
| 3 · `cross_section` | Tam cevap en az iki farklı bölüm veya maddeden ayrı iddialar gerektiriyor ve kanıtlar farklı sayfalara yayılıyor | Lisans ve yüksek lisans başvurularında istenen belgeler nasıl farklılaşıyor? |
| 4 · `distractor` | Güçlü sözcüksel benzerliğe rağmen farklı kapsam, tarih veya koşul nedeniyle yanıltan bir yer var | A modeli için çalışma sıcaklığı aralığı nedir? Belgede B modelinin benzer tabiri de geçiyor. |
| 5 · `paraphrase` | Soru aynı bilgiyi gündelik dille, kaynağın temel terimlerinin çoğunu değiştirmiş biçimde istiyor | Taksitli bir alışverişten vazgeçmek için ne kadar zamanım var? |
| 6 · `direct_fact` | Tek bilgi, kaynakla yakın terimler, anlaşılır ve bağımsız soru | Kurum raporunda poliklinik sayısı nasıl tanımlanıyor? |

Tek hüküm iki sayfaya taşmışsa tek zorunlu grup içinde tut. Tek başına sayfa sayısı bölümler arası etiketini belirlemez. Taranmış düz metin için OCR bayrağı yeterlidir. Çeldirici sayfada hangi koşulun farklı olduğunu yaz. İkinci bir geçerli cevap varsa alternatif olarak işaretle.

### 2.1. Cevapsız kayıtlar

`answerable=false`, `reference_answer=null`, `evidence_groups=[]`, `required_claims=[]` ve `evidence_spans=[]` kullan. Her iki anotatör belgenin tamamında ayrı arama yapar. Arama terimlerini, incelenen yakın sayfaları ve eksik gerekli bilgiyi kaydeder. Erişilemeyen veya okunamayan bir sayfa nedeniyle yokluk doğrulanamıyorsa kaydı incelemeye ayır. OCR hatası cevapsızlık kanıtı sayılmaz. Bu sorular erişim metriklerinden çıkarılır, doğru ret ve cevap değerlendirmesine girer.

## 3. Kör inceleme ve uyuşmazlık çözümü

1. **Ajanları ayır.** Üretici A, anotatör B ve anotatör C farklı model ailelerinden seçilir. Üçü de omurga Qwen ailesinin dışında kalır. Bağımsız oturumlarda çalışırlar. Model ve istem sürümlerini kaydet. Ücretli işlem ve haricî yükleme öncesinde proje sahibinin onayını al.
2. **İlk turu kör yürüt.** B ve C'ye yalnız soru ve hedef PDF'nin tamamında arama, sayfa metni ile görüntüye erişim ver. Üreticinin alıntısını, sayfa, tür, gerekçe ve cevap önerisini, diğer anotatörün kararını ve sistem sonuçlarını gizle.
3. **Kanıtı bağımsız bul.** İçindekiler ve bölüm adlarını, eş anlamlı ifadeleri, sözcüksel ve yoğun arama sonuçlarını, ekleri ve yakın sayfaları incele. Tanım, tablo, şekil ve dipnotları görüntüden kontrol et. Alternatifleri ve yetersiz yakın kanıtları ayır.
4. **Kararı kilitle.** Her ajan karar, gerekçe, tür, cevaplanabilirlik, zorluk, grup ve iddia kaydı, arama izi, varsa ret kodu, önerilen düzeltme ve bağımsız metadata etiketlerini (`has_proper_name`, `has_date`, `has_article_number`, `paraphrase_level`, `requires_multi_step`, `reasoning_steps`) yazar. İki ilk kayıt da kilitlenmeden üretici önerisini gösterme. Hakem öncesi uyumu bu ilk kayıtlardan ölç.
5. **Karşılaştır.** İlk turdan sonra üreticinin ve iki ajanın kanıt havuzlarını karşılaştır. Karar, tür, cevap, zorunlu grup veya geçerli alternatif farkını uyuşmazlık olarak kaydet. Aynı ret dışındaki düzenleme farklarını da incele. Ajan kimliklerini gizle ve sunum sırasını kaydet. Hakem gerekçelere ve PDF'ye bakarak nihai kararı yazar. Hakem B veya C ailesindense hangi ailenin kararını ne sıklıkta tercih ettiğini raporla.
6. **Düzeltmeyi doğrula.** İlk kayıtları değiştirmeden değişiklik geçmişi ekle. Anlam, iddia, tür, kanıt veya soru metni değişen kaydı yeniden kör doğrulat. Yeni uyuşmazlığı hakeme gönder. Açık incelemeler nihai kabule girmez.

## 4. Karar ve ret kodları

`accept` değişiklik gerektirmez. `edit` açıkça düzeltilebilen kayıt içindir. Düzeltme doğrulanınca kabul edilir. `reject` için birincil kod ve kısa gerekçe zorunludur. Üreticinin yanlış önerdiği ama bağımsız biçimde düzeltilebilen sayfayı önce düzelt.

| Kod | Ret koşulu |
|---|---|
| R1-yanlis-kaynak | Cevaplanabilir diye sunulan iddiayı tam destekleyen doğrulanabilir kaynak yoktur. Tasarlanmış cevapsız sorular §2.1'i izler. |
| R2-belirsiz | Birden fazla makul yorum vardır ve basit düzeltmeyle ayrılamaz. |
| R3-baglamsiz | Soru “bu maddede” veya “yukarıdaki” gibi erişim öncesi bilinmeyen bir bağlama dayanır. |
| R4-kopya | Kaynak cümle neredeyse aynen kopyalanmıştır. Salt sözcük benzerliği yeterli değildir. |
| R5-mevcut-hukuk | Soru belgenin sürümü dışında bugünkü yürürlük veya güncellik doğrulaması gerektirir. |
| R6-dis-bilgi | Görev dış bilgi, kişisel tavsiye veya başka bir PDF gerektirir. Hedef sürümde eksik olan, belgeye özgü açık soru §2.1'e gider. |
| R7-yinelenen | Aynı bilgi ihtiyacının yakın kopyası veya pilotun aynı kanıtını kullanan kayıt. |

## 5. Üretim ve filtreler

- Türkçe, tek başına anlaşılır sorular yaz. Gerekirse kurum, ürün, dönem ve birimi belirt. Evet/hayır sorusu yazma. Ana sette doğru yeri doğrudan veren sayfa, madde, şekil veya tablo numarası kullanma; bu kural ana sette otomatik rettir. Ayrı kontrollü bir alt grup açıkça `control_direct_location` etiketiyle istenirse istisna yalnız o grupta geçerlidir. Tarih, model ve birim gibi gerekli ayrımları koru. Sağlık ve finans sorularında belge sürümündeki bilgiye bağlı kal.
- Kaynağa yakın sorular ve kullanıcı ihtiyacından başlayan sorular üret. Üretim biçimini sakla. Sistemin test başarısını kabul veya ret ölçütü yapma.
- İlk 150 yeni taslakta filtreleri kalibre et. Türkçe küçük harf eşlemesini, Unicode normalizasyonunu, noktalama, durak sözcükleri ve kökleme sürümünü sabitle. Soru içerik sözcüklerinin kanıt metninde bulunan payını hem ham hem köklenmiş hesapla. İçerik sözcüğü veya karşılaştırılabilir metin yoksa oranı tanımsız bırak.
- %70 üzeri örtüşme ile normalleştirilmiş soru vektörleri arasında 0,92 üzeri kosinüs benzerliğini kalibrasyon sırasında inceleme bayrağı yap. Kullanılan gömme modelini ve sürümünü kaydet. Yanlış kabul ve ret örneklerini incele, son kuralları sürümle. Kaynak alıntısı kontrolünü cevapsızlarda uygulama. Görsel ve OCR uyuşmazlıklarında sayfaya dön.
- Önceki pilotu da kapsayan yakın kopya taraması yap. Tür ve alan bazında filtre öncesi ve sonrası dağılımları, elenen kayıt sayılarını ve gerekçelerini raporla.

## 6. Kalibrasyon, uyum ve insan denetimi

### 6.1. Ajan uyumu

İlk 50 **yeni** taslağı beş alanı kapsayacak şekilde seç. İlk 150 taslak bu kalibrasyon grubunu içerebilir. Ajanların hakem öncesi ilk kararlarını kalibrasyonda ve tüm veri setinde ayrı raporla.

- Üç sınıflı karar ve ikili karar (kabul veya düzeltme / ret) için ayrı Cohen κ hesapla. İki ajanın da sınıflandırdığı kayıtlarda tür κ ver. Her ölçümün paydasını ve karışıklık matrisini göster.
- Her iki ajanın cevaplanabilir bulduğu geçerli kayıtlarda alternatiflerde geçen tüm sayfaların birleşimi için tam eşleşme ve Jaccard hesapla. İki boş kümeyi ortalamaya katma. Ayrıca grup ve alternatiflerin iç sırasını ve yerel kimlikleri yok sayarak kanıt yapısının tam eşleşme oranını ver. Aynı düz sayfa listesi farklı kanıt yapıları taşıyabilir.
- κ < 0,70 ise uyuşmazlıkları incele, kılavuz sürümünü artır ve 30 yeni taslakla yeniden ölç. Sabit sınıftan dolayı hesaplanamayan κ değerini açıkça bildir. Kural değişikliğinden etkilenen kayıtları yeniden incele. Kalibrasyon taslakları son kurallardan geçerse yalnız bir kez sayılır.

### 6.2. İnsan denetimi

Veri dondurulmadan önce kabul ve ret kayıtlarını kapsayan 100 farklı taslak seç. Her alanda aşağıdaki sırayla çakışmayan tabakalar oluştur. Önceki tabakaya atanmış bir kaydı o tabakadan seçilmese bile sonraki havuza aktarma. Her tabakada sabit tohumla yerine koymadan örnekle.

| Tabaka | Alan başına | Toplam |
|---|---:|---:|
| Cevapsız | 2 | 10 |
| Görsel veya taranmış | 2 | 10 |
| Ajan uyuşmazlığı | 3 | 15 |
| Kalan retler | 3 | 15 |
| Kalan kabuller | 10 | 50 |
| **Toplam** | **20** | **100** |

Tabaka yetersizse o tabakayı tam say, eksik adedi aynı alandaki kalan kapasiteye dağıt. Tabaka nüfusu, gerçekleşen örnek sayısı, ikame, tohum, seçilme olasılığı ve ağırlığı kaydet. Genel hata oranını tabaka nüfuslarıyla ağırlıklandır. İnsan kararından önceki ajan etiketlerini koru.

Denetçiye önce soruyu ve bağımsız arama yapılabilen PDF'yi göster. Ajan önerisini ve tabakayı gizle. Denetçi cevaplanabilirliği, kanıt sayfalarını, yeterliliği ve kabul/düzeltme/ret kararını kaydetsin. Kısayollar A/R/E olabilir. En geç 60 dakikada ara ver. Kararı kilitledikten sonra uyuşmazlığı göster. Sistematik hatada ilgili partiyi yeniden incele. Düzeltmeden önceki hata oranını ayrıca raporla. **İnsan kararları tamamlanmadan veri setini dondurma.**

Kararlılık için seçilecek 100 test sorusu ayrı bir örneklemdir. Cevap hakemi için önerilen 50 soru × 2 anonim cevap incelemesi de ayrı bir çalışmadır. İkisini de bu denetime sayma. Veri kartında yalnız gerçekten yapılan incelemeleri ve kapsamlarını açıkla.

## 7. Örnekleme ve bölme

Veri seti 20 PDF, 3.866 fiziksel sayfa ve **750 sorudan** oluşur. Her alanda dört belge ve 150 soru vardır.

1. Alan kotasını belgelerin sayfa sayılarının karekökleri oranında dağıt. Tam sayıya indir ve kalan kontenjanları kesir kısmı en büyük belgelere ver. Konum dilimlerinden sabit tohumla bölüm, tablo ve şekil seç. Her belgeye tüm soru türlerini zorla ekleme.
2. %30–40 ret varsayımında yaklaşık 1.072–1.250 taslak planla. İlk 150 kayıttan gerçekleşen kabul oranını hesapla. Eksik alan ve türleri yeni taslaklarla tamamla. Pilotun 36 sorusu yalnız regresyon içindir.
3. İnsan denetiminden sonra aynı madde, paragraf, tablo satırı, şekil, eşdeğer hüküm, belge sürümü veya yakın kopyayla bağlı kayıtları kümelendir. Dolaylı bağlantıları da izle. Cevapsızları ortak boş kanıttan dolayı birleştirme. Soru anlamı ve yanıltıcı kaynak bağlarını incele.
4. Aynı kümeyi tek bölmede tut. Alan, belge ve türe göre sabit tohumla yaklaşık %10 dev ve %90 test ayır. Alan başına yaklaşık 15 dev ve 135 test hedefle. Kümeler bölünmez, kotalardan sapma gerekçesi raporlanır.

Donmuş veri setindeki dağılım:

| Ana tür | Toplam | Dev | Test |
|---|---:|---:|---:|
| direct_fact | 308 | 31 | 277 |
| paraphrase | 99 | 10 | 89 |
| cross_section | 122 | 12 | 110 |
| distractor | 140 | 14 | 126 |
| unanswerable | 37 | 4 | 33 |
| table_visual | 44 | 4 | 40 |
| **Toplam** | **750** | **75** | **675** |

Test grubunda 642 cevaplanabilir, 33 cevapsız soru vardır. Son sürümde geçersiz sayfa, çözümsüz anlaşmazlık, pilotla ortak kanıt ve dev/test küme kesişimi kontrollerini kaydet. Kaynak, soru, bölme ve kılavuz sürümlerini sabitle. Erişim sistemlerine yalnız `query` ve `document_id` ver. Tür, zorluk, cevap, anotasyon ve doğru sayfa değerlendirme katmanında kalır.
