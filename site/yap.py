"""Siteyi üretir. Kaynaklar: results/v1/tables, docs/rehber, data/v1/sources.json. Yalnız bu klasöre yazar."""
import html, json, re, shutil
from pathlib import Path
B = Path(__file__).resolve().parent
KOK = B.parent
D = json.loads((KOK / "results/v1/tables/metrics.json").read_text("utf8"))
e = html.escape
yz = lambda x, d=1: f"{x*100:.{d}f}".replace(".", ",").replace("-", "−")
bn = lambda x: f"{x:,}".replace(",", ".")

# ---------- veri ----------
tok = {}
for r in D["maliyet"]:
    if r["asama"] in ("Arama", "Cevap"):
        tok.setdefault(str(r["id"]), {})[r["asama"]] = r["girdi"]
fark = {r["sistem"]: r for r in D["ana"] if r["kume"] == "20_belge" and r["olcut"] == "recall5"}
S = []
for r in D["erisim"]:
    i = r["id"]
    if i == "18":
        continue
    f, t = fark.get(i, {}), tok.get(i, {})
    top = None if i == "P12" or not t.get("Cevap") else round(((t.get("Arama") or 0) + t["Cevap"]) / 675)
    S.append(dict(id=i, ad=r["ad"], r=r["r"], y=r["y"], r1=r["recall@1"], r10=r["recall@10"], n=r["n"], hata=r["hata"],
                  fark=f.get("fark"), alt=f.get("alt"), ust=f.get("ust"), p=f.get("p_holm"), tok=top))
G = {k: {} for k in ("tur", "alan")}
SIRA = dict(tur=["direct_fact", "paraphrase", "distractor", "cross_section", "table_visual"], alan=["hukuk", "finans", "egitim", "saglik", "muhendislik"])
for k in G:
    for g in SIRA[k]:
        G[k][g] = {r["id"]: [r["r"], r["y"], r["n"]] for r in D[k] if r["grup"] == g and r["id"] != "18"}
AIL = dict(
    klasik=dict(ad="Klasik arama", ac="Kelime eşleşmesi, anlam benzerliği veya ikisi birden.", id=["5", "2", "4", "1"]),
    hybrid=dict(ad="Geliştirilmiş Hybrid", ac="Hybrid aramaya dil modeliyle ek bir adım koyar.", id=["9", "8", "7", "6"]),
    agac=dict(ad="Ağaç", ac="Belgenin bölümlerinden veya özetlerinden bir ağaç kurar.", id=["10", "P11", "P12", "11", "12"]),
    graf=dict(ad="Graf", ac="Kişi, kurum ve kavramları birbirine bağlar.", id=["14", "13"]),
    ajan=dict(ad="Ajan ve öz denetim", ac="Dil modeli sonucu denetler veya sıradaki adımı kendi seçer.", id=["17", "16", "15", "3"]),
    gorsel=dict(ad="Görsel ve çok kipli", ac="Sayfanın görüntüsünü ya da çok kipli vektörünü kullanır.", id=["21", "19"]))
T = [{k: r[k] for k in ("eksen", "v", "puan", "fark", "alt", "ust", "holm_ortak", "olcut")} for r in D["teknik"]]
(B / "varlik/veri.js").write_text("const V=" + json.dumps(dict(s=S, g=G, t=T, ail=AIL), ensure_ascii=False) + ";\n", "utf8")
SS = {s["id"]: s for s in S}
(B / "indir").mkdir(exist_ok=True)
for n in ("ana", "erisim", "teknik", "alan", "tur"):
    shutil.copyfile(KOK / f"results/v1/tables/{n}.csv", B / f"indir/{n}.csv")

# ---------- iskelet ----------
MENU = [("siralama", "Sıralama"), ("yontemler", "Yöntemler"), ("karsilastir", "Karşılaştır"), ("teknikler", "Teknikler"), ("maliyet", "Maliyet"), ("rehber", "Rehber"), ("veri-seti", "Veri seti"), ("nasil-olctuk", "Nasıl ölçtük")]
LOGO = '<svg viewBox="0 0 25 29" aria-hidden="true"><path d="M2 1.500h14l7 7v19H2z" fill="none" stroke="currentColor" stroke-width="2.200"/><path d="M6 13h13v6H6z" fill="#ffd93b"/><path d="M6 23h8" stroke="currentColor" stroke-width="2"/></svg>'
AYGUN = '<svg class="ay" viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.500A8.500 8.500 0 0 1 9.500 4a8.500 8.500 0 1 0 10.500 10.500z"/></svg><svg class="gun" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4.200"/><path d="M12 2.500v2.500M12 19v2.500M2.500 12H5M19 12h2.500M5.300 5.300l1.800 1.800M16.900 16.900l1.800 1.800M5.300 18.700l1.800-1.800M16.900 7.100l1.800-1.800"/></svg>'
KY = json.loads((KOK / "data/v1/sources.json").read_text("utf8"))
AD = {"H03_ALT_MEVZUAT": "Türk Borçlar Kanunu", "H04_ALT_TBMM_ARCHIVE": "1961 Anayasası", "H02": "Tüketicinin Korunması Hakkında Kanun ve ikincil mevzuatı", "S02": "Türkiye Beslenme Rehberi 2022", "S03": "Sağlıkta Kalite Standartları, Hastane", "S04": "Hanehalkı Sağlık Araştırması 2017", "F04_ALT_ARCHIVE": "ASELSAN 2024 finansal tabloları", "F03_ALT_SAYISTAY": "BDDK 2024 Sayıştay denetim raporu", "ALT_E_MEB": "Millî Eğitim İstatistikleri 2023-24", "E03": "YÖKAK Değerlendirme Programları Kılavuzu", "SCAN2_E_MEB_SURA8": "Sekizinci Millî Eğitim Şûrası, 1970", "M_ALT_TARIM_SU": "Su Verimliliği Strateji Belgesi 2023-2033", "M02": "Kıyı, liman, demiryolu ve hava meydanı deprem yönetmeliği", "SCAN2_M_ITU_TEZI": "Şehirlerarası kamyon trafiği tezi, İTÜ", "M04": "TEİAŞ ototransformatör şartnamesi"}
RAF = "".join(f'<i style="height:{max(4, x["pdf_page_count"] / 5.2):.0f}px" data-b="{e(AD.get(x["code"], x["title"]))}" data-n="{x["pdf_page_count"]}"></i>' for a in SIRA["alan"] for x in sorted((y for y in KY if y["field"] == a), key=lambda y: -y["pdf_page_count"]))
GIT = "https://github.com/umitaltinozzz/docbenchtr"
GITL = '<svg class="gh" viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 0C3.580 0 0 3.580 0 8c0 3.540 2.290 6.530 5.470 7.590.4.070.55-.17.55-.38 0-.19-.01-.82-.01-1.490-2.010.37-2.530-.49-2.690-.94-.09-.23-.48-.94-.82-1.130-.28-.15-.68-.52-.01-.53.63-.01 1.080.58 1.230.82.72 1.210 1.870.87 2.330.66.07-.52.28-.87.51-1.070-1.780-.2-3.640-.89-3.640-3.950 0-.87.31-1.590.82-2.150-.08-.2-.36-1.020.08-2.120 0 0 .67-.21 2.200.82.64-.18 1.320-.27 2-.27s1.360.09 2 .27c1.530-1.040 2.200-.82 2.200-.82.44 1.100.16 1.920.08 2.120.51.56.82 1.270.82 2.150 0 3.070-1.870 3.750-3.650 3.950.29.25.54.73.54 1.480 0 1.070-.01 1.930-.01 2.200 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.420-3.580-8-8-8z"/></svg>'
def sayfa(yol, ad, baslik, ozet, govde, kod="", ek=""):
    k = "../" if "/" in yol else ""
    akt = {"yontem": "yontemler", "rehber": "rehber"}.get(yol.split("/")[0], yol)
    menu = "".join(f'<a href="{k}{u}.html"{" aria-current=page" if u == akt else ""}>{t}</a>' for u, t in MENU)
    t = f'''<!doctype html><html lang="tr" data-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(baslik)}</title><meta name="description" content="{e(ozet)}"><link rel="canonical" href="https://umitaltinozzz.github.io/docbenchtr/{"" if yol == "index" else yol + ".html"}"><meta property="og:type" content="website"><meta property="og:site_name" content="DocBenchTR"><meta property="og:title" content="{e(baslik)}"><meta property="og:description" content="{e(ozet)}"><meta property="og:url" content="https://umitaltinozzz.github.io/docbenchtr/{"" if yol == "index" else yol + ".html"}"><meta property="og:image" content="https://umitaltinozzz.github.io/docbenchtr/varlik/kapak.png"><meta name="twitter:card" content="summary_large_image"><link rel="icon" href="{k}varlik/simge.svg"><link rel="stylesheet" href="{k}varlik/stil.css"><script>try{{document.documentElement.dataset.theme=localStorage.getItem('tema')||'light'}}catch{{}}</script></head>
<body data-sayfa="{kod}" data-kok="{k}"{ek}><a class="atla" href="#icerik">İçeriğe geç</a><header class="tepe"><div class="sar"><a class="logo" href="{k}index.html">{LOGO}DocBenchTR</a><nav class="menu" aria-label="Ana menü">{menu}</nav><a class="ikd" href="{GIT}" aria-label="GitHub deposu" title="GitHub deposu">{GITL}</a><button class="ikd" id="tema" aria-label="Koyu temaya geç">{AYGUN}</button><button class="ikd" id="ac" aria-expanded="false" aria-label="Menü"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16"/></svg></button></div></header>
<main id="icerik">{govde}</main>
<footer class="alt"><div class="sar"><div class="katki"><h2>Kodu açık. İncele, dene, geliştir.</h2><div class="ey"><a class="btn" href="{GIT}">{GITL}GitHub’da aç</a><a class="btn iki" href="{GIT}/issues/new">Hata veya öneri bildir</a></div></div>
<div class="sut4"><div><a class="logo" href="{k}index.html">{LOGO}DocBenchTR</a><p>Uzun Türkçe belgelerde 21 RAG yönteminin açık karşılaştırması.</p></div><nav aria-label="Sonuçlar"><h3>Sonuçlar</h3><a href="{k}siralama.html">Sıralama</a><a href="{k}karsilastir.html">Karşılaştır</a><a href="{k}teknikler.html">Teknikler</a><a href="{k}maliyet.html">Maliyet</a></nav><nav aria-label="Öğren"><h3>Öğren</h3><a href="{k}yontemler.html">Yöntemler</a><a href="{k}rehber.html">RAG rehberi</a><a href="{k}nasil-olctuk.html">Nasıl ölçtük</a><a href="{k}nasil-olctuk.html#sinirlar">Sınırlar</a></nav><nav aria-label="Açık kaynak"><h3>Açık kaynak</h3><a href="{GIT}">Kaynak kod</a><a href="{GIT}/tree/main/results/v1">Sonuç tabloları</a><a href="{k}veri-seti.html#indir">CSV indir</a><a href="{GIT}/blob/main/LICENSE">MIT lisansı</a></nav></div></div>
<div class="raf" aria-hidden="true"><div class="sar">{RAF}</div></div><div class="son-s"><div class="sar"><span>Hazırlayan: Ümit Altınöz</span><span>Ziyaretler çerez kullanmadan sayılır.</span></div></div></footer><div id="ipucu" role="status"></div>
<script src="{k}varlik/veri.js"></script><script src="{k}varlik/ikon.js"></script><script src="{k}varlik/akis.js"></script>{f'<script src="{k}varlik/sahne.js"></script>' if kod == "ana" else ""}<script src="{k}varlik/app.js"></script><script data-goatcounter="https://docbenchtr.goatcounter.com/count" async src="https://gc.zgo.at/count.v5.js" crossorigin="anonymous" integrity="sha384-atnOLvQb9t+jTSipvd75X2yginT4PjVbqDdlJAmxMm+wYElFmeR6EmLP5bYeoRVQ"></script></body></html>'''
    (B / f"{yol}.html").parent.mkdir(exist_ok=True)
    (B / f"{yol}.html").write_text(t, "utf8")
    return yol
(B / "varlik/simge.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#0f2138"/><path d="M9 6h10l5 5v15H9z" fill="#fff"/><path d="M12 14h9v5h-9z" fill="#ffd93b"/></svg>', "utf8")
bas = lambda h, p, iz="": f'<div class="sar bas">{iz}<h1>{h}</h1><p>{p}</p></div>'
bol = lambda ic, bant=0: f'<section class="bol{" bant" if bant else ""}"><div class="sar">{ic}</div></section>'
bb = lambda h, p="", sag="": f'<div class="bolbas"><div><h2>{h}</h2>{f"<p>{p}</p>" if p else ""}</div>{sag}</div>'
def kiyas(L):
    return '<div class="kiyas">' + "".join(f'<div><span>{a}</span><i{" class=b" if i == 0 else ""} style="width:{v*100:.1f}%"></i><b>{yz(v)}</b></div>' for i, (a, v) in enumerate(L)) + "</div>"
tk = {t["v"]: t for t in T}
tv = G["tur"]["table_visual"]

# ---------- ana sayfa ----------
sayfa("index", "", "DocBenchTR: Türkçe belgelerde RAG karşılaştırması", "21 RAG yöntemi, 20 Türkçe belge, 675 test sorusu.", f'''
<section class="giris" id="giris" data-bel="{",".join(str(x["pdf_page_count"]) for x in KY)}"><canvas aria-hidden="true"></canvas><div class="sar"><div class="soz"><h1>3.866 sayfada doğru sayfayı kim buluyor?</h1><p>21 RAG yöntemini aynı 20 Türkçe belge ve aynı 675 test sorusuyla karşılaştırdık.</p><div class="ey"><a class="btn" href="siralama.html">Sıralamayı gör</a><a class="btn iki" href="yontemler.html">Yöntemleri incele</a></div></div>
<div class="arama"><div class="soru"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6.500"/><path d="M16 16l4.500 4.500"/></svg><span id="yazi"></span><i></i><b id="durum"></b></div><div class="ornek"><button data-soru>Başvuru süresi kaç gündür?</button><button data-soru>İtiraz hangi kuruma yapılır?</button><button data-soru>Tablodaki üst sınır nedir?</button></div><p>Her kart bir sayfa, her sıra bir belge. Arama temsilîdir.</p></div></div></section>''' +
bol(bb("Genel sıralama", "Kanıtın ilk 5 sayfada bulunma oranı, %. 642 cevaplanabilir soru.", '<a href="siralama.html">Ayrıntılı sıralama</a>') + '<div class="kay"><div class="cubuk" id="cubuk"></div></div><p class="not"><span class="k"></span>Birinciden farkı istatistiksel olarak kesin olmayanlar. Bir çubuğa basarak yöntemin sayfasını aç.</p>', 1) +
bol(bb("Ne öğrendik?") + '<div class="bulgu">' +
f'<div><h3>Basit birleşim, karmaşık yöntemleri geçti</h3><p>Kelime ve anlam aramasını birleştiren Hybrid; ağaç, graf ve ajan yöntemlerinin hepsinden çok kanıt buldu.</p>{kiyas([("Hybrid", SS["5"]["r"]), ("RAPTOR", SS["10"]["r"]), ("PageIndex ağaç", SS["P11"]["r"]), ("Hybrid ajan", SS["17"]["r"]), ("LightRAG", SS["14"]["r"])])}<a href="siralama.html">Sıralamaya git</a></div>'
f'<div><h3>En büyük kazancı cross-encoder getirdi</h3><p>Hybrid sonuçlarını küçük ve özel bir modelle yeniden sıralamak işe yaradı. Aynı işi büyük dil modeline yaptırmak sonucu düşürdü.</p>{kiyas([("Cross-encoder ile", tk["cross_encoder_rerank"]["puan"]), ("Hybrid", SS["5"]["r"]), ("LLM ile", tk["llm_rerank"]["puan"])])}<a href="teknikler.html">Teknikleri karşılaştır</a></div>'
f'<div><h3>Türkçe kök bulma işe yaramış görünüyor</h3><p>“Kitapların” ile “kitap” aynı sayılınca BM25 daha çok sayfa buldu. Bu ikili için ayrı istatistik testi yapmadık.</p>{kiyas([("BM25 + kök", SS["2"]["r"]), ("BM25", SS["1"]["r"])])}<a href="yontem/2.html">Yöntemi incele</a></div>'
f'<div><h3>Tablo ve görselde Gemini öne çıktı</h3><p>Genel sıralamada onuncu olan Gemini Embedding 2, tablo ve görsel sorularında en yüksek değeri aldı. Bu grupta yalnız {tv["5"][2]} soru var.</p>{kiyas([("Gemini Embedding 2", tv["21"][0]), ("Hybrid", tv["5"][0]), ("ColQwen2", tv["19"][0])])}<a href="yontem/21.html">Yöntemi incele</a></div></div>') +
bol(bb("Vektörlü ve vektörsüz arama", "Biri metni parçalayıp benzerini arar, diğeri belgenin bölümleri arasında ilerler.", '<a href="karsilastir.html">İstediğin iki yöntemi karşılaştır</a>') +
f'''<div class="vs"><div class="yol"><h3>Hybrid</h3><p>Kelime ve anlam araması</p><div id="vek"></div></div><table class="orta"><thead><tr><th style="text-align:center">Hybrid</th><th></th><th style="text-align:center">PageIndex</th></tr></thead><tbody>{"".join(f"<tr><td>{a}</td><td>{o}</td><td>{b}</td></tr>" for a, o, b in [(yz(SS["5"]["r"]), "sayfa bulma, %", yz(SS["P11"]["r"])), (yz(SS["5"]["y"]), "cevap puanı, %", yz(SS["P11"]["y"])), (bn(SS["5"]["tok"]), "soru başına token", bn(SS["P11"]["tok"])), ("0", "indekslenemeyen belge", "2")])}</tbody></table><div class="yol"><h3>PageIndex ağaç</h3><p>Bölüm ağacında ilerleme</p><div id="siz"></div></div></div>''', 1), "ana")

# ---------- sıralama ----------
k2 = {r["kapsam"]: r for r in D["k2"]}
KOL = [("ad", "Yöntem"), ("r", "Recall@5 %"), ("fark", "Hybrid’den fark, puan"), ("r1", "Recall@1 %"), ("r10", "Recall@10 %"), ("y", "Cevap %"), ("hata", "Geçersiz"), ("tok", "Token / soru")]
sayfa("siralama", "", "Sıralama | DocBenchTR", "21 RAG yönteminin sayfa bulma ve cevap sonuçları.", bas("Sıralama", "Yöntemleri sayfa bulma veya cevap başarısına göre sırala, soru türüne ya da alana göre daralt.") +
f'''<section class="bol" style="padding-top:0"><div class="sar"><div class="bolbas"><p id="aciklama"></p><div class="arac"><div class="seg" id="olcu"><button data-v="r" aria-pressed="true">Sayfa bulma</button><button data-v="y" aria-pressed="false">Cevap</button></div><label>Sorular<select id="kesit"></select></label><label>Öne çıkar<select id="aile"></select></label></div></div><div class="kay"><div class="cubuk" id="cubuk"></div></div><p class="not" id="renk"></p></div></section>''' +
bol(bb("Bütün sonuçlar", "Sütun başlığına basınca tablo ona göre sıralanır.") + '<div class="kay"><table id="tab"><thead><tr>' + "".join(f'<th{" class=m" if a == "ad" else ""}><button data-s="{a}">{b}</button></th>' for a, b in KOL) + '</tr></thead><tbody></tbody></table></div><p class="not"><span class="gn">Farkın çizgisi %95 güven aralığıdır.</span> Kırmızı, Holm düzeltmesinden sonra da anlamlı kalan farkı gösterir. Geçersiz sütunu, 642 sorunun kaçında geçerli sayfa listesi üretilemediğini verir.</p>', 1) +
bol(bb("Kim nerede güçlü?", "Recall@5, %. Her sütunun en yükseği sarıyla işaretli.", '<div class="seg" id="hsec"><button data-v="tur" aria-pressed="true">Soru türü</button><button data-v="alan" aria-pressed="false">Alan</button></div>') + '<div class="kay"><table id="isi"></table></div><p class="not">Küçük gruplarda sıra kolay değişir. Bu tabloda fark testi yapılmadı.</p>') +
bol(f'<div class="iki2"><div><h2>Belgenin tamamını modele vermek</h2><p>K2 adlı uzun bağlam denemesi sıralamada yok, çünkü 675 sorunun yalnız {k2["Sığan"]["n"]} tanesinde belge modele sığdı.</p></div><div><p>Belge sığınca cevaplar iyiydi: hakemin puanlayabildiği {k2["Puanlı"]["n"]} sorunun tamamı tam puan aldı. Hybrid aynı sorularda %{yz(k2["Puanlı"]["hybrid"])} aldı.</p><p class="ik">Bu sorular yalnız {k2["Puanlı"]["belge"]} belgeden geliyor, bu yüzden genellenemez.</p></div></div>', 1), "siralama")

# ---------- yöntemler ----------
import subprocess
UZUN = json.loads(subprocess.run(["node", "-e", "const I={};" + (B / "varlik/akis.js").read_text("utf8") + ";process.stdout.write(JSON.stringify(Object.fromEntries(Object.entries(F).map(([k,v])=>[k,v[2]]))))"], capture_output=True, check=True).stdout.decode("utf8"))
KISA = {"5": "Kelime ve anlam aramasını birleştirir.", "2": "Kelimeleri köküne indirip arar.", "4": "Metnin anlamını sayılarla karşılaştırır.", "1": "Ortak kelimelere bakar.", "9": "Bulduğunu okuyup yeniden arar.", "8": "Soruyu beş farklı biçimde arar.", "7": "Parçalara bağlam notu ekler.", "6": "İlk 20 sayfayı dil modeline sıralatır.", "10": "Özetlerden ağaç kurar.", "P11": "Bölüm ağacında doğru dalı seçer.", "P12": "Bölüm ağacında ajanla dolaşır.", "11": "Yalnız başlıklara bakıp seçer.", "12": "Başlıklarda ajanla dolaşır.", "14": "Graf ile Hybrid aramayı birleştirir.", "13": "Bağlı kavramları izler.", "17": "Ajan, Hybrid aramayı araç olarak kullanır.", "16": "Sonuç zayıfsa soruyu düzeltir.", "15": "Kanıt yetmezse yeniden arar.", "3": "Ajan yalnız metin arar ve sayfa okur.", "21": "Google’ın çok kipli vektör modeli.", "19": "Sayfanın görüntüsüne bakar."}
UY = {"7": "Bağlam notunu, sayfanın kendisi ile önceki ve sonraki sayfa üzerinden Qwen3.5 9B yazdı.",
"6": "Sıralayan model Qwen3.5 9B. Model bazı sorularda geçerli bir sıra döndürmedi; bu sorular sıfır sayıldı. Düşüşün bir bölümü buradan geliyor.",
"10": "Özgün RAPTOR benzer parçaları kümeler. Burada art arda gelen parçalar gruplanıp özetlendi. Bu yüzden sonuç, RAPTOR yazılımının kendisini temsil etmez.",
"P11": "Gerçek PageIndex yazılımı kullanıldı. İki belgenin ağacı kurulamadı ve o belgelerin soruları sıfır sayıldı. Yalnız indekslenebilen 18 belgede Recall@5 %77,2 oldu; Hybrid aynı belgelerde %89,9 aldı.",
"P12": "Gerçek PageIndex ağacı ve ajanı kullanıldı. İki belgenin ağacı kurulamadı. Aramada harcanan token kaydedilmedi.",
"11": "PageIndex yazılımının kendisi değildir. Belgenin başlıklarıyla çalışan basit bir uyarlamadır.", "12": "PageIndex yazılımının kendisi değildir. Belgenin başlıklarıyla çalışan basit bir uyarlamadır.",
"13": "Microsoft GraphRAG paketi çalıştırılmadı. Her sayfadan en çok altı varlık çıkaran kendi uygulamamız kullanıldı. Sonuç, özgün yazılımı temsil etmez.",
"14": "LightRAG paketi çalıştırılmadı. Her sayfadan en çok altı varlık çıkaran kendi uygulamamız kullanıldı. Sonuç, özgün yazılımı temsil etmez.",
"15": "Özgün Self-RAG, bu iş için eğitilmiş bir model kullanır. Burada aynı fikir Qwen3.5 9B’ye istemle yaptırıldı.",
"16": "Özgün yöntem ayrı bir değerlendirme modeli ve web araması kullanır. Burada değerlendirmeyi Qwen3.5 9B yaptı, web araması yok.",
"17": "Ajanı Qwen3.5 9B yönetti. Hybrid araması, metin arama ve sayfa okuma araçlarını kullandı.", "3": "Ajanı Qwen3.5 9B yönetti. Yalnız metin arama ve sayfa okuma araçları vardı.",
"21": "Google’ın harici servisiyle ölçüldü. Diğer yöntemlerin sonuçları görüldükten sonra eklendi.", "19": "ColQwen2 modeli sayfa görüntüleriyle çalıştı. Metin çıkarma ve OCR kullanılmadı.",
"5": "BM25 ve E5 listeleri RRF ile birleşti. RRF sabiti geliştirme sorularında 30 seçildi. Teknik deneylerinin de tabanı budur.",
"8": "Asıl soru ve modelin yazdığı en çok dört yeni soru kullanıldı. RRF sabiti 60; Hybrid’de 30. Bu fark ayrıca sınanmadı.", "9": "En çok üç arama adımı yapıldı. RRF sabiti 60; Hybrid’de 30. Bu fark ayrıca sınanmadı.",
"4": "multilingual-e5-base modeli ve tam arama kullanıldı. Yaklaşık dizin yok.", "1": "Aramada yapay zekâ modeli çalışmaz. Parçalar belgenin yapısına göre bölündü.", "2": "Türkçe Snowball kök bulucu kullanıldı. Diğer her şey BM25 ile aynı."}
GR = {"1": 8, "2": 8, "3": 8, "4": 9, "5": 10, "6": 15, "7": 17, "8": 13, "9": 14, "10": 18, "11": 19, "12": 19, "P11": 19, "P12": 19, "13": 20, "14": 20, "15": 21, "16": 22, "17": 23, "19": 25, "21": 25}
RB = json.loads((B / "rehber.json").read_text("utf8"))
MD = sorted((KOK / "docs/rehber").glob("[0-9]*.md"))
slug = lambda i: MD[i - 1].stem[3:].replace("ü", "u")
RAD = [x["title"] for x in RB]
RAD[4], RAD[5], RAD[14], RAD[18], RAD[19], RAD[22], RAD[23], RAD[24], RAD[27] = "Belge işleme ve OCR", "Parçalama", "Yeniden sıralama", "PageIndex ve vektörsüz arama", "Graf ile arama", "Ajanlı RAG ve MCP", "Ajan hafızası olarak RAG", "Görsel arama", "Üretim ortamında RAG"
RAD[3], RAD[6], RAD[7], RAD[8], RAD[10], RAD[12], RAD[13], RAD[15], RAD[26] = "Vektör veritabanı", "Üst veri ve filtreleme", "Kelime araması: BM25 ve kök bulma", "Temel RAG", "Soruyu yeniden yazma", "Çoklu soru", "Alt sorular ve çok adımlı arama", "Bağlam sıkıştırma", "RAG nasıl değerlendirilir?"
RAD[9], RAD[25] = "Hybrid arama ve RRF", "Uzun bağlam ve RAG"

sayfa("yontemler", "", "Yöntemler | DocBenchTR", "21 RAG yönteminin çalışma biçimi ve sonucu.", bas("Yöntemler", "Altı ailede 21 yöntem. Her birinin sayfasında hareketli akışını, sonucunu ve özgün sürümden farkını bulursun.") + '<div class="sar" style="padding-bottom:60px">' + "".join(
    f'<section class="ail"><div><h2 style="font-size:24px">{a["ad"]}</h2><p>{a["ac"]}</p></div><div class="yk">' + "".join(f'<a href="yontem/{i.lower()}.html"><b>{e(SS[i]["ad"])}</b><strong>{yz(SS[i]["r"])}</strong><i data-mini="{i}"></i><span>{KISA[i]}</span></a>' for i in a["id"]) + "</div></section>" for a in AIL.values()) + '<p class="not">Kartlardaki sayı Recall@5 yüzdesidir. ColiVara servisi depolama hatası verdiği için ölçülemedi ve burada yok.</p></div>', "yontemler")
AT = dict(direct_fact="doğrudan bilgi", paraphrase="farklı ifade", cross_section="çok bölümlü", table_visual="tablo ve görsel", distractor="çeldiricili")
for no, s in enumerate(S):
    i = s["id"]
    tt = sorted(((G["tur"][g][i][0], g) for g in G["tur"]), reverse=True)
    if s["fark"] is None:
        fk = "Genel sıralamada birinci. Multi-hop ve Multi-query ile arasındaki fark kesin değil."
    else:
        fk = f'Hybrid’den {yz(abs(s["fark"]))} puan daha az kanıt buldu. ' + ("Bu fark istatistiksel olarak anlamlı." if s["p"] < .05 else "Bu fark kesin değil; şans eseri de oluşabilir.")
    on, so = S[no - 1] if no else None, S[no + 1] if no + 1 < len(S) else None
    sayfa(f"yontem/{i.lower()}", "", f'{s["ad"]} | DocBenchTR', KISA[i], f'''<div class="sar bas" style="padding-bottom:30px"><div class="iz"><a href="../yontemler.html">Yöntemler</a></div><h1>{e(s["ad"])}</h1><p>{UZUN[i]}</p>
<dl class="oz"><div><dt>Sıra</dt><dd>{no+1} / 21</dd></div><div><dt>Sayfa bulma</dt><dd>%{yz(s["r"])}</dd></div><div><dt>Cevap puanı</dt><dd>%{yz(s["y"])}</dd></div><div><dt>Token / soru</dt><dd>{bn(s["tok"]) if s["tok"] else "Kayıt yok"}</dd></div><div><dt>Geçersiz sonuç</dt><dd>{s["hata"]} / 642</dd></div></dl></div>
<div class="sar" style="padding-bottom:56px"><div data-akis="{i}"></div></div>''' +
    bol(f'<div class="iki2"><div><h2>Bizim ölçümde</h2><p>{fk}</p><p>En çok {AT[tt[0][1]]} sorularında (%{yz(tt[0][0])}), en az {AT[tt[-1][1]]} sorularında (%{yz(tt[-1][0])}) kanıt buldu.</p></div><div><h2>Nasıl uyguladık?</h2><p>{UY[i]}</p><p><a href="../rehber/{slug(GR[i])}.html">Rehberde oku: {e(RAD[GR[i]-1])}</a></p></div></div>', 1) +
    bol(bb("Soru türü ve alana göre", "Recall@5, %.", "" if i == "5" else f'<a href="../karsilastir.html?a={i}&b=5">Hybrid ile karşılaştır</a>') + '<div id="profil"></div>' ) +
    f'<div class="sar"><div class="gez">{f"""<a href="{on["id"].lower()}.html">Bir üst sıra: {e(on["ad"])}</a>""" if on else "<span></span>"}{f"""<a href="{so["id"].lower()}.html">Bir alt sıra: {e(so["ad"])}</a>""" if so else ""}</div></div>', "yontem", f' data-id="{i}"')

# ---------- karşılaştır, teknikler, maliyet ----------
sayfa("karsilastir", "", "Karşılaştır | DocBenchTR", "İki RAG yöntemini yan yana incele.", bas("Karşılaştır", "İki yöntem seç, akışlarını ve sonuçlarını yan yana gör.") + '''<div class="sar"><div class="arac" style="margin-bottom:34px"><label>Birinci<select id="a"></select></label><button class="dug" id="degis">Yer değiştir</button><label>İkinci<select id="b"></select></label></div><div style="display:grid;gap:44px;padding-bottom:60px"><div id="fa"></div><div id="fb"></div></div></div>''' + bol(bb("Sonuçlar") + '<div class="kay"><table id="olc"></table></div><p class="not">Bu fark sütunu doğrudan çıkarma işlemidir. İstatistik testi yalnız Hybrid ile yapılan karşılaştırmalarda var; <a href="siralama.html">Sıralama</a> sayfasında görebilirsin.</p>', 1) + bol(bb("Soru türü ve alana göre", "Recall@5, %.") + '<div id="profil"></div>'), "karsilastir")
sayfa("teknikler", "", "Teknikler | DocBenchTR", "Hybrid aramada tek parça değişince sonuç nasıl değişiyor?", bas("Teknikler", "Hybrid’i sabit tuttuk ve her denemede yalnız bir parçayı değiştirdik. Böylece farkın nereden geldiği görülüyor.") +
'''<section class="bol" style="padding-top:0"><div class="sar"><figcaption style="margin:0 0 18px"><span><span class="k a"></span>▲ anlamlı artış</span><span><span class="k e"></span>▼ anlamlı düşüş</span><span><span class="k g"></span>kesin değil</span></figcaption><div class="kay svgk"><div data-eksen="hepsi"></div></div><p class="not">Nokta farkı, çizgi %95 güven aralığını gösterir. Birim yüzde puandır. Anlamlılık, 23 denemenin tamamı için yapılan Holm düzeltmesine göredir. * Bağlam sıkıştırma sayfa listesini değiştirmediği için cevap puanıyla ölçüldü.</p></div></section>''' +
bol(bb("Sonuçtan ne çıkar?") + f'''<div class="bulgu"><div><h3>Cross-encoder ekle</h3><p>Tek anlamlı artış burada: {yz(tk["cross_encoder_rerank"]["fark"])} puan, Recall@5 %{yz(tk["cross_encoder_rerank"]["puan"])}. Cevap kalitesine etkisini ölçmedik.</p></div><div><h3>Dil modeline sıralatırken dikkat et</h3><p>LLM ile sıralama {yz(abs(tk["llm_rerank"]["fark"]))} puan kaybettirdi. Model bazı sorularda geçerli bir sıra döndürmedi.</p></div><div><h3>Veritabanı seçimi sonucu değiştirmedi</h3><p>Qdrant ve OpenSearch aynı ortalamayı verdi. Seçimi hız ve bakım kolaylığına göre yapabilirsin.</p></div><div><h3>Soruyu bölmek zarar verdi</h3><p>Alt sorulara bölme {yz(abs(tk["decomposition"]["fark"]))}, HyDE {yz(abs(tk["hyde"]["fark"]))} puan düşürdü.</p></div></div>''', 1), "teknikler")
sayfa("maliyet", "", "Maliyet | DocBenchTR", "RAG yöntemlerinin token yükü ve başarısı.", bas("Maliyet", "<span class=gn>Yukarıda ve solda olan yöntem az okuyup çok kanıt bulur. Koyu noktalar, daha az tokenla geçilemeyen yöntemler.</span><span class=tl>Az okuyandan çok okuyana sıralı. Koyu çubuklar, daha az tokenla geçilemeyen yöntemler.</span>") +
'''<section class="bol" style="padding-top:0"><div class="sar"><p class="ik gn" style="font-size:14px;margin-bottom:8px">Kanıtın ilk 5 sayfada bulunma oranı, %</p><div class="kay svgk"><div id="sac"></div></div></div></section>''' +
bol('<div class="iki2"><div><h2>Bu sayı neyi kapsıyor?</h2><p>Aramada ve cevap yazarken dil modeline verilen giriş tokenı. Toplam 675 soruya bölündü.</p><p>İndeks kurma, hakem ve vektör modelinin tokenı dahil değil. PageIndex açamadığı iki belgenin sorularında token harcamadı.</p></div><div><h2>Neden süre ve fiyat yok?</h2><p>Yöntemler farklı ekran kartlarında ve farklı paralellikte çalıştı. Süreleri yan yana koymak yanıltıcı olurdu.</p><p>PageIndex ajanının arama tokenı kaydedilmedi, bu yüzden grafikte yok.</p></div></div>', 1), "maliyet")

# ---------- rehber ----------
BOLUM = [("Başlangıç", range(1, 5)), ("Belgeyi hazırlama", range(5, 8)), ("Arama", range(8, 11)), ("Soruyu iyileştirme", range(11, 15)), ("Sonucu iyileştirme", range(15, 18)), ("Yapı ve graf", range(18, 21)), ("Kendini denetleyen ve ajanlı", range(21, 25)), ("Görsel ve uzun belge", range(25, 27)), ("Uygulama", range(27, 29))]
AK = {1: "5", 2: "vek", 3: "idx", 4: "vdb", 5: "ocr", 6: "par", 7: "met", 8: "2", 9: "4", 10: "5", 11: "rew", 12: "hyd", 13: "8", 14: "9", 15: "6", 16: "sik", 17: "7", 18: "10", 19: "P11", 20: "13", 21: "15", 22: "16", 23: "17", 24: "haf", 25: "19", 26: "uzn", 27: "deg", 28: "ure"}
EKS = {2: "embedding", 4: "store", 5: "extraction", 6: "chunking", 7: "metadata", 11: "rewrite", 12: "hyde", 13: "multi_query", 14: "decomposition", 15: "llm_rerank,cross_encoder_rerank", 16: "context_compression"}
def md(t):
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", re.sub(r"`(.+?)`", r"<code>\1</code>", e(t, False)))
    out, L = [], None
    for s in t.split("\n"):
        m = re.match(r"\s*(?:(\d+)\.|-)\s+(.*)", s)
        if m:
            k = "ol" if m[1] else "ul"
            if L != k:
                out += ([f"</{L}>"] if L else []) + [f"<{k}>"]; L = k
            out.append("<li>" + re.sub(r"^(İşe yarar|İşe yaramaz|Kısmen işe yarar|Yaramaz|Yarar):", r"<b>\1:</b>", m[2]) + "</li>")
        elif s.strip():
            if L: out.append(f"</{L}>"); L = None
            out.append(f"<p>{s}</p>")
    return "".join(out + ([f"</{L}>"] if L else []))
ilk = lambda i: RB[i - 1]["blocks"][0][1]
sayfa("rehber", "", "RAG rehberi | DocBenchTR", "28 konuda Türkçe RAG rehberi.", bas("RAG rehberi", "RAG’in ne olduğundan üretim ortamına kadar 28 kısa konu. Her birinde hareketli bir şema var.") + '<div class="sar" style="padding-bottom:60px">' + "".join(f'<section class="ail"><div><h2 style="font-size:24px">{b}</h2></div><div class="yk">' + "".join(f'<a href="rehber/{slug(i)}.html"><b>{e(RAD[i-1])}</b><i data-mini="{AK[i]}"></i></a>' for i in r) + "</div></section>" for b, r in BOLUM) + "</div>", "rehber")
for i in range(1, 29):
    yan = "".join(f"<b>{b}</b>" + "".join(f'<a href="{slug(j)}.html"{" aria-current=page" if j == i else ""}>{e(RAD[j-1])}</a>' for j in r) for b, r in BOLUM)
    x = RB[i - 1]["blocks"]
    ys = [k for k, v in GR.items() if v == i]
    olc = ""
    if i in EKS or ys:
        olc = "<h2>Bizim ölçümde</h2>"
        if i in EKS:
            olc += f'<p>Hybrid aramada yalnız bu parça değişince Recall@5’teki fark{" yerine cevap puanındaki fark" if i == 16 else ""}, yüzde puan:</p><div class="kay svgk" style="margin:16px 0 22px"><div data-eksen="{EKS[i]}"></div></div>'
        if ys:
            olc += '<table><thead><tr><th class="m">Yöntem</th><th>Sıra</th><th>Recall@5 %</th><th>Cevap %</th></tr></thead><tbody>' + "".join(f'<tr><td class="m"><a href="../yontem/{s["id"].lower()}.html">{e(s["ad"])}</a></td><td>{S.index(s)+1}</td><td>{yz(s["r"])}</td><td>{yz(s["y"])}</td></tr>' for s in S if s["id"] in ys) + "</tbody></table>"
    kay = re.findall(r"\[([^\]]+)\]\((https?://[^)]+)\)", MD[i - 1].read_text("utf8").split("## Kaynaklar")[-1])
    kay = f'<h2>Kaynaklar</h2><ul>{"".join(f"""<li><a href="{e(u)}">{e(a)}</a></li>""" for a, u in kay)}</ul>' if kay else ""
    sayfa(f"rehber/{slug(i)}", "", f"{RAD[i-1]} | RAG rehberi", ilk(i)[:150], f'<div class="sar reh"><div><button class="yanac" aria-expanded="false"><span>Tüm konular</span><b>{i} / 28</b></button><nav class="yan" aria-label="Rehber konuları">{yan}</nav></div><article class="mak"><h1>{e(RAD[i-1])}</h1><p class="gir">{e(ilk(i), False)}</p><div data-akis="{AK[i]}"></div>' + "".join(f"<h2>{e(a)}</h2>{md(t)}" for a, t in x[1:]) + olc + kay + f'<div class="gez" style="margin-top:48px">{f"""<a href="{slug(i-1)}.html">Önceki: {e(RAD[i-2])}</a>""" if i > 1 else "<span></span>"}{f"""<a href="{slug(i+1)}.html">Sonraki: {e(RAD[i])}</a>""" if i < 28 else ""}</div></article></div>', "rehberk")

# ---------- veri seti ----------
hy = {r["grup"]: r for r in D["belge"] if r["id"] == "5"}
AA = dict(hukuk="Hukuk", finans="Finans", egitim="Eğitim", saglik="Sağlık", muhendislik="Mühendislik")
bel = ""
for a in SIRA["alan"]:
    L = sorted((x for x in KY if x["field"] == a), key=lambda x: -x["pdf_page_count"])
    bel += f'<section class="alan"><h3>{AA[a]}, {bn(sum(x["pdf_page_count"] for x in L))} sayfa</h3><div class="bel">' + "".join(f'<div><canvas data-n="{x["pdf_page_count"]}" data-t="{int(hy[x["code"]]["tarama"] > .99)}" aria-hidden="true"></canvas><h4>{e(AD.get(x["code"], x["title"]))}</h4><p>{x["pdf_page_count"]} sayfa, {hy[x["code"]]["n"]} soru{", taranmış" if hy[x["code"]]["tarama"] > .99 else ""}</p></div>' for x in L) + "</div></section>"
assert sum(x["pdf_page_count"] for x in KY) == 3866 and len(KY) == 20
ORN = dict(direct_fact=("Doğrudan bilgi", "Cevap tek yerde açıkça yazıyor.", "Başvuru süresi kaç gündür?"), paraphrase=("Farklı ifade", "Soru, belgedeki kelimeleri kullanmıyor.", "Evrak vermek için ne kadar zamanım var?"), distractor=("Çeldiricili", "Belgede benzer ama yanlış bilgi de var.", "İkinci başvurunun süresi kaç gündür?"), cross_section=("Çok bölümlü", "Cevap için birden çok yeri okumak gerekiyor.", "Süre ne kadar ve hangi durumda uzar?"), table_visual=("Tablo ve görsel", "Cevap bir tabloda veya şekilde.", "Tabloya göre 2023’teki toplam nedir?"))
sayfa("veri-seti", "", "Veri seti | DocBenchTR", "20 Türkçe belge, 3.866 sayfa, 750 soru.", bas("Veri seti", "Beş alandan 20 Türkçe belge ve bu belgeler için yazılmış 750 soru. Aşağıdaki her kare bir sayfa.") + f'<div class="sar"><figcaption style="margin:0 0 22px"><span><span class="k"></span>metin içeren PDF</span><span><span class="k" style="background:none;border:1.5px solid var(--gri)"></span>tamamı taranmış PDF</span></figcaption>{bel}</div>' +
bol(bb("Soru türleri", "Örnekler temsilîdir. Gerçek test sorularını paylaşmıyoruz.") + '<div class="kay"><table class="kart"><thead><tr><th class="m">Tür</th><th class="m">Ne sınıyor?</th><th class="m">Örnek</th><th>Test sorusu</th></tr></thead><tbody>' + "".join(f'<tr><td class="m"><b>{a}</b></td><td class="m">{b}</td><td class="m ik">{c}</td><td>{G["tur"][g]["5"][2]}</td></tr>' for g, (a, b, c) in ORN.items()) + '<tr><td class="m"><b>Cevapsız</b></td><td class="m">Bilgi belgede yok, sistem bunu söylemeli.</td><td class="m ik">Başvuru ücreti kaç liradır?</td><td>33</td></tr></tbody></table></div>', 1) +
bol('<div class="iki2"><div><h2>Sorular nasıl hazırlandı?</h2><p>Soruları ve kanıt sayfalarını dil modelleri hazırladı, iki model birbirinden bağımsız etiketledi. 100 kaydı insan inceledi: 62 kabul, 28 düzeltme, 10 ret. Bu reddedilen kayıtların hepsi cevapsız sorulardı ve kontrol edilip cevapsız olarak tutuldu.</p><p>750 sorunun 75’i ayar seçmek, 675’i son ölçüm için ayrıldı.</p></div><div><h2>Bilinmesi gerekenler</h2><p>İki modelin soru türü uyumu hedeflenen 0,70 değerinin biraz altında kaldı (κ 0,688). Bütün sorular insan tarafından tek tek kontrol edilmedi.</p><p>Veri seti henüz yayımlanmadı. Lisans ve belgelerin paylaşım izinleri netleşmeden soruları ve PDF’leri dağıtmıyoruz.</p></div></div>') +
'<div id="indir"></div>' + bol(bb("Sonuç dosyaları", "Toplu sonuçlar CSV biçiminde. Soru ve cevap metinleri dosyalarda yok.") + '<table><tbody>' + "".join(f'<tr><td class="m"><a href="indir/{f}.csv" download>{f}.csv</a></td><td class="m" style="white-space:normal">{t}</td></tr>' for f, t in [("ana", "Yöntemlerin sırası, Hybrid’den farkı, güven aralığı ve p değeri"), ("erisim", "Recall@1, 5 ve 10 ile diğer sıralama ölçüleri"), ("teknik", "23 teknik denemenin farkları"), ("alan", "Beş alana göre sonuçlar"), ("tur", "Beş soru türüne göre sonuçlar")]) + "</tbody></table>", 1), "veri")

# ---------- nasıl ölçtük ----------
sayfa("nasil-olctuk", "", "Nasıl ölçtük | DocBenchTR", "Recall@5, cevap puanı ve istatistik yöntemi.", bas("Nasıl ölçtük?", "Her yöntem aynı soruyu aldı, en iyi sayfalarını sıraladı. İlk 5 sayfada kanıt var mı diye baktık.") +
bol(bb("Kendin dene", "Soru: Başvuru ne zaman kapanıyor ve iki istisna nedir?") + '<div class="hes"><div class="sy" id="sy"></div><div class="son"><span class="ik">Recall@5</span><b id="puan"></b><ul id="gr"></ul><p id="kal" class="ik"></p><p class="not">Sarı çizgi kanıtı gösterir. 4. ve 9. sayfa aynı bilgiyi veriyor, biri yeterli. İstisnalar için 7 ve 8 birlikte gerekli.</p></div></div>', 1) +
bol('<div class="iki2"><div><h2>Cevap puanı</h2><p>Bütün yöntemlerde cevabı aynı model yazdı: Qwen3.5 9B. Model, bulunan ilk 5 sayfayı okudu. Cevabı Granite 3.3 8B puanladı.</p><p>50 soruya ait 100 cevabı ayrıca insan puanladı. İnsan ve hakem model 85 cevapta aynı kararı verdi.</p></div><div><h2>Fark gerçek mi?</h2><p>Aynı belgeden gelen sorular birbirine benzer. Bu yüzden soruları tek tek değil, belgeleriyle birlikte yeniden örnekledik ve %95 güven aralığı çıkardık.</p><p>Çok sayıda karşılaştırma yapınca bazıları şans eseri anlamlı çıkar. Bunu Holm düzeltmesiyle azalttık.</p></div></div>') +
'<div id="sinirlar"></div>' + bol(bb("Sınırlar") + '''<div class="bulgu"><div><h3>Hakem model cömert</h3><p>Hybrid’in şüpheli görünen 20 tam puanlı cevabını elle inceledik; 8 tanesi açıkça hatalıydı. Cevap puanları gerçekte olduğundan yüksek olabilir. Sayfa bulma sonucu bundan etkilenmez.</p></div><div><h3>Bazı yöntemler uyarlama</h3><p>RAPTOR, GraphRAG, LightRAG, Self-reflective, Corrective ve başlık yöntemleri özgün yazılımın kendisi değil. Farkı her yöntemin sayfasında yazıyor.</p></div><div><h3>20 belge sınırlı bir örnek</h3><p>Sonuçlar bu belgeler, bu modeller ve bu ayarlar için geçerli. Ayar soruları da aynı belgelerden geldi.</p></div><div><h3>Belge baştan biliniyor</h3><p>Yöntemlere hangi belgede arayacakları söylendi. Binlerce belge arasından doğrusunu bulmayı ölçmedik.</p></div></div>''', 1), "olcum")

(B / "hakkinda.html").unlink(missing_ok=True)
YOL = sorted(p.relative_to(B).as_posix() for p in B.rglob("*.html"))
(B / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + "".join(f"<url><loc>https://umitaltinozzz.github.io/docbenchtr/{'' if y == 'index.html' else y}</loc></url>\n" for y in YOL) + "</urlset>\n", "utf8")
print(len(YOL), "sayfa")
