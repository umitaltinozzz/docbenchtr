from pathlib import Path
import os,json
root=Path(__file__).resolve().parents[3];os.chdir(root)
p=Path('results/v1/figures');p.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(root/'.mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np
D=json.loads(Path('results/v1/tables/metrics.json').read_bytes())
ink='#111D33';teal='#007648';coral='#B32F36';blue='#2666C7';muted='#485870'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0,'svg.hashsalt':'dbtr','axes.titleweight':'bold','font.size':11})
def tr(x,n=1):return f'{x:.{n}f}'.replace('.',',').replace('-', '−')
def start(title,subtitle,h=6,w=11):
 global f
 f=plt.figure(figsize=(w,h))
 f.text(.025,1-.32/h,title,fontsize=18,weight=700)
 f.text(.026,1-.64/h,subtitle,fontsize=10.5,color=muted)
def finish(name,src):
 f.text(.026,.15/f.get_figheight(),'DocBenchTR    /    '+src,fontsize=9,color=muted)
 for ext in ['svg','png']:f.savefig(p/(name+'.'+ext),dpi=300,metadata={'Date':None} if ext=='svg' else {})
 plt.close(f)
def pct(a):
 a.xaxis.set_major_formatter(FuncFormatter(lambda x,i:tr(x,0)))
def bar(a,labs,values,lim=100,color=teal,dec=1):
 y=np.arange(len(labs))
 a.barh(y,values,height=.55,color=color)
 a.set_yticks(y,labs);a.invert_yaxis();a.set_axisbelow(True);a.grid(axis='x',color='#e1eaed')
 a.set_xlim(0,lim*1.12);pct(a)
 for i,v in enumerate(values):a.text(v+lim*.012,i,tr(v,dec),va='center',fontsize=10,weight=600)
def area(l=.24,b=.12,r=.96,top=.8):return f.add_axes([l,b,r-l,top-b])
names={x['id']:x['ad'] for x in D['erisim']}
r=D['ana'][:21]
start('İlk beş sayfada kanıt erişimi','642 cevaplanabilir soru   /   Sol tarafta Recall@5 (%), sağda Hybrid’e göre fark ve %95 güven aralığı (puan)',9.4,12)
a=area(.21,.085,.56,.90);bar(a,[x['ad'] for x in r],[x['ortalama']*100 for x in r],color=[teal if i<3 else blue for i in range(21)])
b=area(.62,.085,.97,.90);b.set_ylim(a.get_ylim());b.set_yticks([]);b.axvline(0,color=muted,lw=1)
for i,x in enumerate(r[1:],1):
 c=teal if x['p_holm']>.05 else coral
 b.plot([100*x['alt'],100*x['ust']],[i,i],color=c,lw=2);b.scatter(100*x['fark'],i,color=c,s=24)
b.grid(axis='x',alpha=.16);pct(b)
finish('01-siralama','ana.csv    •    K2 ayrı değerlendirildi. Sağda yeşil aralıklar Holm sonrasında anlamlı fark bulunmayan yöntemlerdir.')
start('Tam belge için kapsam daralıyor','K2    /    Paydalar, aynı sorulara verilen Hybrid sonuçlarıyla eşleşir.')
bar(area(.24,.58,.93,.84),['Test sorusu','Bağlama sığan','Cevaplanabilir','Puanlanabilen'],[675,75,73,46],675,blue,0)
bar(area(.24,.12,.93,.45),['K2 • erişim','Hybrid • erişim','K2 • tam puan','Hybrid • tam puan'],[100*D['k2'][j][s] for j in [1,2] for s in ['k2','hybrid']],color=[teal,blue]*2)
finish('02-k2','k2.csv    •    Erişim 73 soru, tam puan 46 soru ve üç belge. Alt panel yüzde gösterir.')
labels={'egitim':'Eğitim','finans':'Finans','hukuk':'Hukuk','saglik':'Sağlık','muhendislik':'Mühendislik','paraphrase':'Yeniden ifade','distractor':'Çeldiricili','cross_section':'Bölümler arası','table_visual':'Tablo / görsel','direct_fact':'Doğrudan','strong':'Güçlü','weak':'Zayıf','medium':'Orta','<50':'Kısa','50-200':'Orta','>200':'Uzun'}
def heat(key,title,num):
 rows=D[key];cols=list(dict.fromkeys(x['grup'] for x in rows));ids=[x['sistem'] for x in r]
 if key=='uzunluk':cols=['<50','50-200','>200']
 if key=='baslik':cols=['weak','medium','strong']
 a0={(x['id'],x['grup']):x for x in rows}
 mat=np.array([[100*a0[s,g]['r'] for g in cols] for s in ids])
 start(title,'Recall@5 (%)   /   Parantez içi soru sayısı. Küçük alt gruplar keşifsel yorumlanmalıdır.',9)
 a=area(.245,.06,.975,.815);im=a.imshow(mat,aspect='auto',vmin=0,vmax=100,cmap=LinearSegmentedColormap.from_list('db',['#F7FAFF','#B3D4FF','#123E91']))
 a.set_xticks(range(len(cols)),[labels.get(g,g)+'\n('+str(a0['5',g]['n'])+')' for g in cols]);a.xaxis.tick_top();a.set_yticks(range(len(ids)),[names[s] for s in ids])
 for (i,j),x in np.ndenumerate(mat):
  rgb=np.array(im.cmap(im.norm(x))[:3])
  lum=np.dot(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722])
  a.text(j,i,tr(x),ha='center',va='center',color='white' if lum<.179 else 'black',fontsize=10)
 finish(num+'-'+key,key+'.csv    •    Sistemler ana tablonun sırasıyla gösterildi.')
for num,key,title in [('03','alan','Beş alanda erişim başarısı'),('04','tur','Soru türüne göre erişim başarısı'),('05','uzunluk','Belge uzunluğuna göre erişim'),('06','baslik','Başlık yapısına göre erişim'),('07','ocr','Referans sayfası ile OCR kesişimi')]:heat(key,title,num)
start('İndekslenemeyen belgelerin etkisi','PageIndex ve Hybrid   /   Recall@5 (%)')
u=[x for x in D['ana'] if x['olcut']=='recall5']
bar(area(),[n+'  ·  '+str(d)+' belge' for n in ['Hybrid','Ağaç','Ajan'] for d in [20,18]],[100*next(x['ortalama'] for x in u if x['sistem']==s and x['kume'].startswith(str(d))) for s in ['5','P11','P12'] for d in [20,18]],color=[blue,teal]*3)
finish('08-pageindex','ana.csv    •    642 sorudan 568 soruya geçişte S02 ve İTÜ tezi dışarıda bırakıldı.')
variants='Tika|Docling|Tesseract|PaddleOCR|olmOCR|Sayfa|Sabit parçalar|Anlamsal|Küçükten büyüğe|BGE-M3|Qdrant exact|Qdrant HNSW|OpenSearch|Yeniden yazma|HyDE|Çoklu sorgu|Ayrıştırma|LLM rerank|Cross-encoder|Sıkıştırma|Bölüm filtresi|Kaynakça filtresi|Alan filtresi'.split('|')
start('Teknik değişikliklerin etkisi','Hybrid’e göre Recall@5 farkı (yüzde puan)   /   642 soru. Sıkıştırma ayrı cevap ölçütüyle değerlendirildi.',9)
a=area(.24,.075,.96,.90)
rows=[(v,x['fark']*100) for v,x in zip(variants,D['teknik'],strict=True) if x['olcut']=='r5']
a.axvline(0,color=ink,lw=.8);a.set_yticks(range(len(rows)),[v for v,x in rows]);a.invert_yaxis()
for i,(v,x) in enumerate(rows):
 a.barh(i,x,color=coral if x<0 else teal,height=.58);a.text(x+(.2 if x>=0 else -.2),i,tr(x,2),va='center',ha='left' if x>=0 else 'right')
a.set_xlim(-15.5,7);pct(a)
finish('09-teknik','teknik.csv    •    Sıfır fark aynı sayfa sırasını garanti etmez.')
start('Kanıt kapsamı ve hakemin tam puanı','Cevap girdisinin tamamı   /   Geçerli gözlemler, yüzde')
rows=[x for x in D['kanit'] if x['id']=='tam_girdi' and x['grup']!='unknown']
bar(area(.32,.16,.94,.79),[v+'  (n='+str(x['n'])+')' for v,x in zip(['Tam','Kısmi','Tamamlanan grup yok'],rows)],[100*x['tam']/x['n'] for x in rows],color=[teal,blue,coral])
finish('10-kanit','kanit.csv    •    Çok sayfalı bir grupta tek sayfa yeterli bilgiyi içerebilir. İlişki nedensellik göstermez.')
start('İnsan ile otomatik hakem nerede ayrışıyor?','100 anonim yanıt    /    Hücreler karar sayısını gösterir.')
a=area(.24,.15,.8,.73);a.imshow([[30,1,4],[2,0,6],[2,0,55]],aspect='auto',cmap='GnBu');a.set_xticks(range(3),['Yanlış','Kısmi','Tam']);a.xaxis.tick_top();a.set_yticks(range(3),['Yanlış','Kısmi','Tam']);a.set_ylabel('İnsan');a.set_title('Otomatik hakem',pad=28)
for i,x in enumerate(D['uyum']):
 for j,u in enumerate(['yanlis','kismi','tam']):a.text(j,i,x[u],ha='center',va='center',color='white' if x[u]>40 else ink,fontsize=18)
finish('11-uyum','uyum.csv    •    85 aynı karar. Karesel ağırlıklı κ = 0,814.')
start('Doğru ret ve yanlış ret','Cevapsız 33 ve cevaplanabilir 642 soru   /   Ret oranı (%)',9)
rows=D['cevap'][:21]
for k,l,t,color in [('dogru_ret_orani',.23,'Doğru ret',teal),('yanlis_ret_orani',.64,'Yanlış ret',coral)]:
 a=area(l,.08,l+.32,.86);bar(a,[x['ad'] if l<.5 else '' for x in rows],[x[k]*100 for x in rows],color=color);a.set_title(t)
finish('12-ret','cevap.csv    •    Teknik hata ret olarak sayılmadı.')
start('Yeniden sıralamada kaybın kaynağı','Hybrid’in 15,32 puanlık Recall@5 avantajı    /    642 soru')
rows=D['rerank'];bar(area(.34,.15,.94,.80),['Geçersiz veya boş çıktı (83)','Kısa liste (281)','En az beş sonuç (278)'],[100*rows[i]['r_contribution'] for i in [1,3,4]],11,[coral,blue,teal],2)
finish('13-rerank','rerank.csv    •    Gözlenen farkın ayrıştırmasıdır. Aday havuzlarının RRF ayarları da farklıdır.')
start('İlk dört yöntemin sırası ölçüte bağlı','Dört puanlama senaryosu    /    Düşük sıra numarası daha yüksek puan gösterir.')
a=area(.075,.2,.79,.78);xx=['oran','oran_yoksuz','oran_kanitli','oran_tam_kanitli']
for i,x in enumerate(D['senaryo'][:4]):
 ranks=[1+sum(y[k]>x[k] for y in D['senaryo']) for k in xx]
 a.plot(range(4),ranks,'o-',color=[teal,coral,blue,ink][i],lw=2.6,ms=8)
 a.text(3.08,ranks[-1],x['ad'],va='center')
a.set_xlim(-.1,3.05);a.set_ylim(4.3,.7);a.set_yticks([1,2,3,4]);a.grid(axis='y',alpha=.2);a.set_xticks(range(4),['Hakem','Şüpheli yanıtlar\nhariç','Ortak sayfa\nşartıyla','Tam kanıt\nşartıyla'])
finish('14-senaryo','senaryo.csv    •    Eşit puanlar aynı sıradadır. Şüpheli ifadelerin tamamı hata kabul edilemez.')
start('Üç koşuda aynı kalan sayfa sırası','100 soru    /    Durum ve ilk on sayfa aynı olan kayıt sayısı',7.2)
rows=D['kararlilik'];bar(area(.25,.10,.94,.86),[x['ad'] for x in rows],[x['sira'] for x in rows],color=[teal if x['id'].startswith('P') else blue for x in rows],dec=0)
finish('15-kararlilik','kararlilik.csv    •    Aynı hata da eşleşme sayılır. P12’de yanıt sınırı değişmiştir.')
start('Bağlam sıkıştırma ile kaynak kullanımı','Cevap üretimi   /   Finansal karşılık ölçülemedi.')
for l,ti,v in [(.16,'Girdi (milyon token, 675 sorgu)',[x['girdi']/1e6 for x in D['maliyet'] if x['asama']=='Cevap' and x['id'] in ('5','compress')]),(.64,'Tam puan (%, 642 soru)',[x['tam_orani']*100 for x in D['cevap'] if x['id'] in ('5','compress')])]:
 a=area(l,.17,l+.31,.74);bar(a,['Hybrid','Sıkıştırma'],v,max(v)*1.10,[teal,blue],2);a.set_title(ti,fontsize=11)
finish('16-maliyet','maliyet.csv ve cevap.csv    •    Eşlenebilir fatura, kredi ve aşama tarifeleri bulunamadı.')

# İşlem düğümleri ve yönlü kenarlar. Renk, aşamanın niteliğini gösterir.
def flow(name,title,sub,nodes,edges,src):
 start(title,sub,5.2)
 ax=area(.01,.075,.99,.81);ax.axis('off');ax.set_xlim(0,12);ax.set_ylim(0,6)
 for i,j in edges:
  x,y=nodes[i][:2];u,v=nodes[j][:2]
  if x==u:a1=(x,y-.66);a2=(x,v+.66)
  else:a1=(x+1.19,y);a2=(u-1.19,v)
  ax.annotate('',xy=a2,xytext=a1,arrowprops=dict(arrowstyle='-|>',lw=1.8,color='#5473A4',mutation_scale=15))
 for x,y,t,b,c in nodes:
  ax.add_patch(plt.Rectangle((x-1.15,y-.62),2.30,1.24,fc=c+'0F',ec=c,lw=1.3))
  ax.text(x,y+.18,t,ha='center',va='center',color=c,fontsize=11.5,weight='bold')
  ax.text(x,y-.23,b,ha='center',va='center',fontsize=10)
 finish(name,src)
flow('17-mimari','Hybrid arama mimarisi','Belge hazırlığında iki dizin kurulur. Sorgu anında iki ayrı sıralama birleşir.',[
 (1.4,3,'Hedef PDF','Fiziksel sayfalar',ink),(4.5,4.7,'BM25 dizini','Sözcükler',blue),(4.5,1.3,'E5 dizini','Parça vektörleri',teal),
 (7.5,4.7,'Terim araması','Sayfa sırası',blue),(7.5,1.3,'Yoğun arama','Sayfa sırası',teal),
 (10.6,3,'RRF','Tek sayfa listesi',ink),(4.5,3,'Soru','Belge kimliği',ink)],
 [(0,1),(0,2),(1,3),(2,4),(6,3),(6,4),(3,5),(4,5)],'Sistem 5    /    Arama sırasında altın etiketler kullanılmaz.')
flow('18-akis','Sayfa ve cevap puanlarının hesabı','İlk beş sayfa iki değerlendirme kolunun ortak girdisidir.',[
 (1.35,3,'Arama','Sıralı sayfalar',blue),(4.45,3,'İlk beş','Sayfa kimlikleri',blue),
 (7.55,4.6,'Grup kontrolü','Referans sayfalar',teal),(10.65,4.6,'Recall@5','Kanıt kapsamı',teal),
 (7.55,1.4,'Qwen3.5-9B','Cevap üretimi',ink),(10.65,1.4,'Granite 3.3','Hakem puanı',ink)],
 [(0,1),(1,2),(2,3),(1,4),(4,5)],'Ana sistemler    /    K2 kontrolünde cevap modeli sığan belgenin tamamını görür.')
from PIL import Image
thumb=Image.new('RGB',(1200,6*256),'#e9eff8')
for i,path in enumerate(sorted(p.glob('[0-9][0-9]-*.png'))):
 pic=Image.open(path);pic.thumbnail((394,250));thumb.paste(pic,(i%3*400,i//3*256))
thumb.save(p/'onizleme.jpg',quality=91)
# Yalnız sunumda kullanılan kanıt ve örneklem grafikleri
p=Path('analiz/uretim/slides');p.mkdir(exist_ok=True)
start('İki kanıt grubundan biri tamamlandı','Kurgusal örnek   /   İlk beş sayfa 10, 80, 21, 8 ve 7',5.7)
a=area(.25,.18,.95,.77);a.set_xlim(0,4);a.set_ylim(0,2)
for n,(s,x,y,c) in enumerate([('10',1,1.5,teal),('80',3,1.5,teal),('20',1,.5,coral),('21',3,.5,teal)]):
 a.scatter(x,y,s=4900,color=c);a.text(x,y,s,ha='center',va='center',color='white',weight='bold',fontsize=24)
a.set_xticks([]);a.set_yticks([1.5,.5],['Son gün\nTamamlandı','İstisnalar\nEksik'],fontsize=15)
for y,t in [(1.5,'veya'),(.5,'ve')]:a.text(2,y,t,fontsize=15,ha='center',va='center')
finish('ornek','Yeşil sayfalar bulundu. Kırmızı sayfa eksik.')
start('Soru kümesinin dağılımı','750 soru   /   Aynı kanıta dayanan sorular aynı bölümde',5.5)
bar(area(.35,.16,.88,.77),['Geliştirme','Test • cevaplanabilir','Test • cevapsız'],[75,642,33],675,[muted,blue,teal],0)
finish('dagilim','Veri kümesi v0.6')
start('Erişimde cross-encoder etkisi','Recall@5 (%)   /   642 cevaplanabilir soru',5.4)
bar(area(.27,.19,.90,.76),['Hybrid','Cross-encoder'],[D['ana'][0]['ortalama']*100,next(v['puan']*100 for v in D['teknik'] if v['v']=='cross_encoder_rerank')],100,[blue,teal],2)
finish('etki','teknik.csv    /    Eşleşmiş fark için %95 GA +2,36 ile +7,02 puan.')
start('Hybrid ile erişim farkı','Yüzde puan   /   %95 güven aralığı',5.3)
a=area(.26,.2,.95,.77);a.axvline(0,color=muted,ls='--')
for i,row in enumerate(D['ana'][1:4]):
 x=row['fark']*100
 a.plot([row['alt']*100,row['ust']*100],[i,i],color=blue,lw=4);a.scatter(x,i,color=ink,s=140,zorder=4)
a.set_yticks(range(3),[x['ad'] for x in D['ana'][1:4]],fontsize=14);a.set_ylim(2.5,-.5)
finish('kapanis','ana.csv    /    Dikey çizgi sıfır farkı gösterir.')
