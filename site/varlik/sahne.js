/* Giriş sahnesi: 3.866 sayfa, 20 belge. Her kart bir sayfa, her sıra bir belge. Kitaplık kullanmaz, WebGL2.
   Sayfalardaki yazılar bu sahne için uydurulmuş örneklerdir, veri setinden alınmadı. */
/* ---- sayfa çizimleri (2B tuval) ---- */
function sayfaCiz(W, H) {
  const o = W / 512, KAG = '#f7f9fd', MUR = '#1b2a40', SOL = '#66768d', SR = 'Georgia,"Times New Roman",serif', SN = 'Inter,"Segoe UI",sans-serif';
  const P = ['Bu bölümdeki hükümler, başvuru sahibinin beyanı ve ekinde sunduğu belgeler esas alınarak uygulanır. Eksik belge bulunması hâlinde ilgili birim yazılı olarak bilgi verir.', 'Değerlendirme, dosyanın kayda alındığı tarihten sonra başlar. Birimler arasında görüş farkı bulunursa konu üst birime iletilir ve sonuç kayıt altına alınır.', 'Kayıtlar elektronik ortamda saklanır. Saklama süresi dolan belgeler, tutanak düzenlenerek arşive devredilir. Devir işlemi yılda bir kez yapılır.', 'İlgili birim, her yılın sonunda uygulama sonuçlarını bir raporda toplar. Raporda önceki yılın değerleri de yer alır ve değişimin nedeni açıklanır.', 'Bu maddede geçen süreler takvim günü olarak hesaplanır. Sürenin son günü tatile rastlarsa süre, izleyen ilk iş gününün sonunda biter.'];
  const L = [], im = [];
  const yeni = (zem = KAG) => { const c = document.createElement('canvas'); c.width = W; c.height = H; const x = c.getContext('2d'); x.scale(o, o); x.fillStyle = zem; x.fillRect(0, 0, 512, 700); x.textBaseline = 'alphabetic'; L.push(c); return x };
  /* [[ ]] arasındaki kelimelerin yerini de döndürür */
  function yaz(x, t, X, Y, en, f, sat, renk = MUR) {
    x.font = f; x.fillStyle = renk; let cx = X, cy = Y, isr = false; const r = []; const bos = x.measureText(' ').width;
    for (let k of t.split(' ')) {
      const ac = k.startsWith('[['), kap = k.includes(']]'); k = k.replace('[[', '').replace(']]', ''); const w = x.measureText(k).width;
      if (cx + w > X + en) { cx = X; cy += sat } if (ac) isr = true; x.fillText(k, cx, cy);
      if (isr) { const s = r[r.length - 1]; if (s && s.y == cy) s.x1 = cx + w; else r.push({ x0: cx, x1: cx + w, y: cy }) } if (kap) isr = false; cx += w + bos
    }
    return { y: cy + sat, r }
  }
  const ust = (x, a, n) => { x.font = `500 11px ${SN}`; x.fillStyle = SOL; x.fillText(a, 48, 44); x.textAlign = 'right'; x.fillText(n, 464, 44); x.textAlign = 'left'; x.fillStyle = '#cbd5e3'; x.fillRect(48, 55, 416, 1) };
  const mad = (x, b, y, p, f = 14.5) => { x.font = `700 ${f}px ${SR}`; x.fillStyle = MUR; x.fillText(b, 48, y); return yaz(x, p, 48, y + f * 1.6, 416, `${f}px ${SR}`, f * 1.55).y + f * .9 };
  const kutu = (r, f, s) => r.map(k => [(k.x0 - 4) / 512, (k.y - f * .92) / 700, (k.x1 + 4) / 512, (k.y + f * .34) / 700]);
  /* 0, 1: kanıt cümlesi olan maddeler */
  [['Başvuru süresi', 'MADDE 12', 'Başvurular, ilanın yayımlandığı tarihten itibaren [[otuz gün içinde]] yapılır. Süresinde yapılmayan başvurular işleme alınmaz.', '34'], ['Sonuca itiraz', 'MADDE 18', 'Sonuca katılmayan başvuru sahibi, itirazını yazılı olarak [[Değerlendirme Kuruluna]] yapar. Kurul dosyayı yeniden inceler.', '51']].forEach(([a, b, t, n], i) => {
    const x = yeni(); ust(x, 'Örnek Yönetmelik', n); let y = mad(x, b.replace(/\d+/, z => z - 1) + '. Genel hükümler', 92, P[i]); y += 12;
    x.font = `700 25px ${SR}`; x.fillStyle = MUR; x.fillText(`${b}. ${a}`, 48, y + 14); const q = yaz(x, t, 48, y + 54, 416, `24px ${SR}`, 36); im.push(kutu(q.r, 24)); y = mad(x, b.replace(/\d+/, z => +z + 1) + '. Uygulama', q.y + 18, P[i + 2]); mad(x, b.replace(/\d+/, z => +z + 2) + '. Süreler', y + 6, P[4])
  });
  /* 2: tablo */
  { const x = yeni(); ust(x, 'Örnek Şartname', '18'); x.font = `700 25px ${SN}`; x.fillStyle = MUR; x.fillText('Tablo 4. Sınır değerler', 48, 102); let y = 138; [['Grup', 'Alt sınır', 'Üst sınır'], ['A', '10', '25'], ['B', '20', '40'], ['C', '40', '65'], ['D', '60', '90'], ['E', '85', '120']].forEach((r, i) => { if (!i) { x.fillStyle = '#e3ecfa'; x.fillRect(48, y, 416, 50) } x.fillStyle = MUR; x.font = `${i ? 500 : 700} 22px ${SN}`; x.fillText(r[0], 64, y + 33); x.textAlign = 'right'; x.fillText(r[1], 300, y + 33); x.fillText(r[2], 446, y + 33); x.textAlign = 'left'; x.fillStyle = '#cbd5e3'; x.fillRect(48, y + 50, 416, 1); if (i == 3) im.push([[52 / 512, (y + 5) / 700, 460 / 512, (y + 46) / 700]]); y += 51 }); mad(x, 'Tablonun kullanımı', y + 42, P[3]) }
  /* 3–7: genel sayfalar */
  { const x = yeni(); ust(x, 'Örnek Kanun', '7'); let y = 92; [1, 2, 3, 0].forEach((k, i) => y = mad(x, `MADDE ${i + 4}`, y, P[k], 14.5)) }
  { const x = yeni(); ust(x, 'Örnek Rapor', '63'); x.font = `700 20px ${SN}`; x.fillStyle = MUR; x.fillText('Yıllara göre değişim', 48, 94);[.42, .55, .5, .68, .74, .9].forEach((v, i) => { x.fillStyle = i == 5 ? '#1d5fd0' : '#a9c4ee'; x.fillRect(62 + i * 67, 320 - v * 190, 44, v * 190); x.fillStyle = SOL; x.font = `500 12px ${SN}`; x.fillText(2019 + i, 68 + i * 67, 340) }); x.fillStyle = '#8b9bb0'; x.fillRect(48, 320, 416, 1.5); let y = yaz(x, P[3], 48, 382, 416, `14.5px ${SR}`, 23).y + 12; y = yaz(x, P[1], 48, y, 416, `14.5px ${SR}`, 23).y + 12; yaz(x, P[2], 48, y, 416, `14.5px ${SR}`, 23) }
  { const x = yeni(); ust(x, 'Örnek Kılavuz', '22'); x.font = `700 20px ${SN}`; x.fillStyle = MUR; x.fillText('Başvuru adımları', 48, 94); let y = 128; ['Formu eksiksiz doldur', 'Belgeleri dosyaya ekle', 'Kayıt numarasını al', 'Sonucu takip et'].forEach((t, i) => { x.fillStyle = '#e3ecfa'; x.beginPath(); x.arc(66, y + 14, 17, 0, 7); x.fill(); x.fillStyle = '#1d5fd0'; x.font = `700 15px ${SN}`; x.fillText(i + 1, 62, y + 19); x.fillStyle = MUR; x.font = `600 16px ${SN}`; x.fillText(t, 98, y + 12); yaz(x, P[i].split('. ')[0] + '.', 98, y + 34, 360, `13px ${SR}`, 19, SOL); y += 122 }) }
  { const x = yeni(); ust(x, 'Örnek Bütçe', '140'); x.font = `700 20px ${SN}`; x.fillStyle = MUR; x.fillText('Ödenek dağılımı', 48, 94); for (let i = 0; i < 17; i++) { const y = 118 + i * 31; if (i % 2 == 0) { x.fillStyle = '#eef3fa'; x.fillRect(48, y, 416, 31) } x.fillStyle = MUR; x.font = `${i ? 400 : 700} 13px ${SN}`; x.fillText(i ? `${i}. kalem` : 'Kalem', 60, y + 20); x.textAlign = 'right';[220, 330, 452].forEach((X, k) => x.fillText(i ? ((i * 137 + k * 311) % 900 + 100) + ',' + (i * 7 + k) % 10 : ['2022', '2023', '2024'][k], X, y + 20)); x.textAlign = 'left' } }
  { const x = yeni(); ust(x, 'Örnek Rapor', '9'); x.font = `700 20px ${SN}`; x.fillStyle = MUR; x.fillText('Genel değerlendirme', 48, 94);[48, 264].forEach((X, k) => { let y = 128;[k, k + 2, k + 1, k + 3].forEach(i => y = yaz(x, P[i % 5], X, y, 198, `13px ${SR}`, 20).y + 10) }); x.fillStyle = KAG; x.fillRect(0, 654, 512, 46) }
  /* 8–12: kapaklar */
  [['Hukuk', '#1d5fd0'], ['Finans', '#143f8f'], ['Eğitim', '#2f73dd'], ['Sağlık', '#17509f'], ['Mühendislik', '#0f3576']].forEach(([a, r]) => { const x = yeni(r); x.fillStyle = '#ffd93b'; x.fillRect(48, 150, 70, 9); x.fillStyle = '#fff'; x.font = `700 58px ${SN}`; x.fillText(a, 46, 236, 420); x.fillStyle = '#ffffff70';[0, 1, 2].forEach(i => x.fillRect(48, 276 + i * 24, [300, 340, 190][i], 7)) });
  return { L, im }
}

function sahne(kok, BEL, ALN) {
  const c = kok.querySelector('canvas');
  const sakin = matchMedia('(prefers-reduced-motion:reduce)').matches, gl = c.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
  const N = BEL.reduce((a, b) => a + b, 0), SIRA = BEL.length, ARA = 1.34, SIK = .066, ZEMIN = [.024, .062, .125];
  let no = -1; const yedek = () => kok.classList.add('yedek');
  if (!gl) return yedek();
  const prog = (v, f) => { const p = gl.createProgram();[[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]].forEach(([t, s]) => { const o = gl.createShader(t); gl.shaderSource(o, '#version 300 es\nprecision highp float;precision highp int;precision mediump sampler2DArray;\n' + s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS) && !gl.isContextLost()) throw Error(gl.getShaderInfoLog(o)); gl.attachShader(p, o) }); gl.bindAttribLocation(p, 0, 'q'); gl.bindAttribLocation(p, 1, 'yer'); gl.linkProgram(p); const n = {}; return { p, u: a => n[a] ??= gl.getUniformLocation(p, a) } };
  const ORT = `const vec3 Z=vec3(${ZEMIN});float dalgaf(vec2 p,float d){float e=p.x*.55+p.y+26.-d;return exp(-e*e*(e>0.?.5:.12));}`;
  const ALAN = prog(`${ORT}
  in vec2 q;in vec4 yer;uniform mat4 M;uniform float t,kur,dalga;uniform vec3 fare,goz;out vec2 u;out float parla,uz,kp,g,ton;flat out float kat;out vec3 n;
  float h(float n){return fract(sin(n*12.9898)*43758.5453);}
  void main(){
    float a=yer.w;kp=step(7.5,yer.y);kat=yer.y;g=clamp(kur*1.9-h(a)*.55-length(yer.xz)*.016,0.,1.);g=1.-pow(1.-g,4.);
    float aci=h(a+3.)*6.283+t*.22;vec3 da=vec3(cos(aci)*(9.+h(a+1.)*27.),5.+h(a+5.)*17.,sin(aci)*(9.+h(a+2.)*23.));
    vec3 k=vec3(yer.x+(h(a+21.)-.5)*.05,(h(a+23.)-.5)*.09+step(.975,h(a+31.))*.2*(1.-kp)+.05*sin(yer.x*.4+yer.z*.3+t*.8),yer.z);
    parla=dalgaf(yer.xz,dalga)*step(.98,g);vec2 m=yer.xz-fare.xy;float f=fare.z*exp(-dot(m,m)*.2);k.y+=parla*.95+f*.8;parla=max(parla,f*.5);
    vec3 p=mix(da,k,g);float e=(1.-g)*(h(a+7.)*9.+t*.5)+.11+h(a+27.)*.07,b=(1.-g)*h(a+9.)*6.+(h(a+29.)-.5)*.05;
    mat3 R=mat3(cos(b),0.,-sin(b),0.,1.,0.,sin(b),0.,cos(b))*mat3(1.,0.,0.,0.,cos(e),-sin(e),0.,sin(e),cos(e));
    p+=R*vec3((q.x-.5)*.95,q.y*1.3,0.);n=R*vec3(0.,0.,1.);u=q;ton=.86+.2*h(a+41.);uz=distance(p,goz);gl_Position=M*vec4(p,1.);
  }`, `${ORT}
  in vec2 u;in float parla,uz,kp,g,ton;flat in float kat;in vec3 n;uniform sampler2DArray T;uniform float sonuk;out vec4 o;
  void main(){
    vec3 k=gl_FrontFacing?texture(T,vec3(u.x,1.-u.y,kat)).rgb:vec3(.9,.93,.97);vec3 m=gl_FrontFacing?n:-n;
    float is=.3+.75*max(dot(normalize(m),normalize(vec3(-.35,.62,.7))),0.),ao=mix(1.,mix(mix(.06,1.,pow(u.y,3.2)),.5+.5*u.y,kp),g);
    vec3 r=k*is*ao*ton*vec3(.86,.94,1.06);r+=smoothstep(.965,1.,u.y)*g*(1.-kp)*.16;
    r=mix(r,r*.35+vec3(.09,.36,.95)*(.25+.95*pow(u.y,1.6)),parla*.86);
    r=mix(r,Z,smoothstep(26.,62.,uz));o=vec4(mix(r,Z,sonuk*(1.-parla)),1.);
  }`);
  const YER = prog(`in vec2 q;uniform mat4 M;out vec2 p;void main(){p=(q-.5)*150.;gl_Position=M*vec4(p.x,-.1,p.y,1.);}`, `${ORT}
  in vec2 p;uniform vec3 goz;uniform float dalga,g,sonuk,B[${SIRA}];out vec4 o;
  void main(){float s=0.;for(int i=0;i<${SIRA};i++){vec2 d=max(abs(p-vec2((float(i)-${((SIRA - 1) / 2).toFixed(1)})*${ARA},.15))-vec2(.46,B[i]),0.);s=max(s,smoothstep(.75,0.,length(d)));}
    vec3 r=mix(Z,vec3(.062,.125,.235),exp(-dot(p,p)*.0026));r*=1.-.8*s*g;r+=vec3(.02,.1,.3)*dalgaf(p,dalga)*exp(-dot(p,p)*.004)*(1.-s);
    r=mix(r,Z,smoothstep(26.,62.,distance(vec3(p.x,0.,p.y),goz)));o=vec4(mix(r,Z,sonuk),1.);}`);
  const TEKV = `in vec2 q;uniform mat4 M;uniform vec3 C,R,U;uniform float pay;out vec2 u;void main(){u=(q-.5)*pay+.5;gl_Position=M*vec4(C+R*(u.x-.5)*.95+U*(u.y-.5)*1.3,1.);}`;
  const TEK = prog(TEKV, `in vec2 u;uniform sampler2DArray T;uniform float kat,im,isik,yan;uniform vec4 I[3];out vec4 o;
  void main(){vec2 w=vec2(u.x,1.-u.y);vec3 k=texture(T,vec3(w,kat),-.6).rgb;
    for(int i=0;i<3;i++){vec4 b=I[i];float e=clamp(im*float(3)-float(i)*.9,0.,1.);if(b.z>b.x&&w.x>b.x&&w.x<mix(b.x,b.z,e)&&w.y>b.y&&w.y<b.w)k*=vec3(1.,.84,.2);}
    k*=1.02-.1*u.x*(1.-w.y)-.1*w.y+yan*(u.x-.5)*.22;vec2 d=min(u,1.-u)*vec2(.95,1.3);k*=.94+.06*smoothstep(0.,.012,min(d.x,d.y));o=vec4(mix(vec3(.04,.1,.2),k,isik),1.);}`);
  const GOL = prog(TEKV, `in vec2 u;uniform float guc;out vec4 o;void main(){vec2 d=max(abs(u-.5)-vec2(.34,.38),0.)*vec2(.95,1.3);o=vec4(0.,.012,.035,guc*pow(smoothstep(.34,0.,length(d)),1.6));}`);
  const EKR = `out vec2 u;void main(){u=vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);gl_Position=vec4(u*2.-1.,0.,1.);}`;
  const BUL = prog(EKR, `in vec2 u;uniform sampler2D A;uniform vec2 y;out vec4 o;void main(){vec3 s=texture(A,u).rgb*.196;s+=(texture(A,u+y*1.41).rgb+texture(A,u-y*1.41).rgb)*.297;s+=(texture(A,u+y*3.29).rgb+texture(A,u-y*3.29).rgb)*.105;o=vec4(s,1.);}`);
  const BIR = prog(EKR, `in vec2 u;uniform sampler2D A,B;uniform float odak;out vec4 o;void main(){vec3 a=texture(A,u).rgb,b=texture(B,u).rgb;vec3 r=mix(a,b,odak)+max(b-.2,0.)*.55;vec2 d=u-vec2(.6,.5);r*=1.-.38*dot(d,d);r+=(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)-.5)/200.;o=vec4(r,1.);}`);
  /* geometri */
  const yer = new Float32Array(N * 4), bas = []; let i = 0;
  BEL.forEach((n, b) => { bas.push(i); for (let j = 0; j < n; j++, i++)yer.set([(b - (SIRA - 1) / 2) * ARA, j == n - 1 ? 8 + ALN[b] : 3 + (i * 7 + b) % 5, (j - n / 2) * SIK, i], i * 4) });
  const vao = gl.createVertexArray(), bosV = gl.createVertexArray(); gl.bindVertexArray(vao);
  const tam = (k, d, n, b) => { gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW); gl.enableVertexAttribArray(k); gl.vertexAttribPointer(k, n, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(k, b) };
  tam(0, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), 2, 0); tam(1, yer, 4, 1);
  /* sayfa dokuları: yazı tipi gelince bir kez daha çizilir */
  const dT = gl.createTexture(), kucuk = innerWidth < 821, dw = kucuk ? 512 : 768, dh = kucuk ? 700 : 1050; let ISA = [];
  const doku = () => { const { L, im } = sayfaCiz(dw, dh); ISA = im; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D_ARRAY, dT); gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGBA8, dw, dh, L.length, 0, gl.RGBA, gl.UNSIGNED_BYTE, null); L.forEach((k, j) => gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, j, dw, dh, 1, gl.RGBA, gl.UNSIGNED_BYTE, k)); gl.generateMipmap(gl.TEXTURE_2D_ARRAY); gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); const a = gl.getExtension('EXT_texture_filter_anisotropic'); if (a) gl.texParameterf(gl.TEXTURE_2D_ARRAY, a.TEXTURE_MAX_ANISOTROPY_EXT, 8) };
  doku(); document.fonts?.load('700 20px Inter', 'Başvuru ğş').then(f => f.length && doku()).catch(() => { });
  /* ara tamponlar */
  const ms = gl.createFramebuffer(), rk = gl.createRenderbuffer(), rd = gl.createRenderbuffer(), hed = [0, 1, 2].map(() => ({ f: gl.createFramebuffer(), t: gl.createTexture(), w: 1, h: 1 }));
  let W, H, pw, ph, dar, olcek = 1, fx = 0, fy = 0, hx = 0, hy = 0, fg = 0, fhg = 0, goz, sag, yuk, ile, a0, b0, kx, ky, M;
  function olc() {
    W = c.clientWidth; H = c.clientHeight; if (!W) return; const d = Math.min(devicePixelRatio || 1, 2) * olcek; pw = c.width = Math.round(W * d); ph = c.height = Math.round(H * d); dar = W < 821;
    const or = Math.min(4, gl.getParameter(gl.MAX_SAMPLES)); gl.bindRenderbuffer(gl.RENDERBUFFER, rk); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, or, gl.RGBA8, pw, ph); gl.bindRenderbuffer(gl.RENDERBUFFER, rd); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, or, gl.DEPTH_COMPONENT24, pw, ph);
    gl.bindFramebuffer(gl.FRAMEBUFFER, ms); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, rk); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rd);
    gl.activeTexture(gl.TEXTURE1); hed.forEach((k, j) => { k.w = j ? pw >> 2 : pw; k.h = j ? ph >> 2 : ph; gl.bindTexture(gl.TEXTURE_2D, k.t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, k.w, k.h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);[[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]].forEach(([a, b]) => gl.texParameteri(gl.TEXTURE_2D, a, b)); gl.bindFramebuffer(gl.FRAMEBUFFER, k.f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, k.t, 0) }); gl.bindFramebuffer(gl.FRAMEBUFFER, null)
  }
  /* vektör işleri */
  const cik = (a, b) => a.map((x, i) => x - b[i]), top_ = (a, b, k = 1) => a.map((x, i) => x + b[i] * k), car = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], nok = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], bir = a => { const u = Math.hypot(...a) || 1; return a.map(x => x / u) }, ara = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
  const kis = x => Math.max(0, Math.min(1, x)), yum = x => { x = kis(x); return x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2 }, dur = x => 1 - Math.pow(1 - kis(x), 4);
  function kamera(t, kur, od) {
    const a = -.52 + Math.sin(t * .08) * .08 + hx * .05, y = .43 - hy * .035 + (1 - kur) * .2, r = (dar ? 42 : 34) + (1 - kur) * 15 - od * 2.2;
    goz = [Math.sin(a) * Math.cos(y) * r, Math.sin(y) * r, Math.cos(a) * Math.cos(y) * r]; ile = bir(goz.map(x => -x)); sag = bir(car(ile, [0, 1, 0])); yuk = car(sag, ile);
    const f = 1 / Math.tan(.3), or = W / H, g = Math.max(or, .62), n = .5, z = 140, A = -(z + n) / (z - n), B = -2 * z * n / (z - n), V = [sag, yuk, ile.map(x => -x)], T = V.map(v => -nok(v, goz)), m = [];
    kx = dar ? 0 : .3; ky = dar ? -.4 : -.1; a0 = f / g; b0 = f * or / g;
    for (let k = 0; k < 4; k++) { const v = k < 3 ? [V[0][k], V[1][k], V[2][k]] : T; m.push(a0 * v[0] - kx * v[2], b0 * v[1] - ky * v[2], A * v[2] + (k == 3 ? B : 0), -v[2]) } M = new Float32Array(m)
  }
  /* ekran noktası (−1..1) ve uzaklıktan dünya konumu */
  const ekr = (x, y, z) => top_(top_(top_(goz, ile, z), sag, (x - kx) * z / a0), yuk, (y - ky) * z / b0);
  let sec = [], q = 0, t0 = null, ilk = true, gorun = true, son = 0, ilkKare = true, bek = false, mt = 0, yav = 0, say = 0;
  const yeni = () => { no++; q = no % 3; sec = [6, 9, 12, 15, 18].map((b, j) => { b -= no % 3; return { i: bas[b] + Math.floor(BEL[b] * (.34 + .11 * ((j * 2 + no) % 5))), im: j == 2, kat: j == 2 ? q : 3 + (j + no * 2 + (j > 2 ? 4 : 0)) % 5 } }) };
  const tekU = (P, C, R, U, pay) => { gl.uniformMatrix4fv(P.u('M'), false, M); gl.uniform3f(P.u('C'), ...C); gl.uniform3f(P.u('R'), ...R); gl.uniform3f(P.u('U'), ...U); gl.uniform1f(P.u('pay'), pay) };
  function kare(z) {
    bek = false; if (!W) olc(); if (!W) return iste(); z /= 1000; if (t0 == null) { t0 = z; yeni() } const dt = son ? z - son : 0; mt += Math.min(.05, dt); son = z;
    /* yavaş cihazda çözünürlüğü düşür */
    if (dt > 0 && dt < .5 && say < 90) { yav += dt; if (++say == 90 && yav / 90 > .03) { olcek = .6; olc() } }
    const gir = ilk ? 1.7 : 0, SON = 12.4 + gir; let u = z - t0; if (u > SON) { t0 = z; ilk = false; yeni(); u = 0 } if (sakin) { u = 9.7; mt = 4 }
    const kur = ilk && !sakin ? kis(u / 3) : 1, v = u - gir, bit = yum((v - 10.4) / 1.3), od = yum((v - 2.9) / 1.5) * (1 - bit), dal = v < .9 || v > 4.6 ? -99 : (v - .9) * 18 - 4;
    hx += (fx - hx) * .05; hy += (fy - hy) * .05; fhg += (fg - fhg) * .08; kamera(mt, 1 - Math.pow(1 - kur, 3), od);
    /* sayfaların yeri */
    const SY = sec.map((k, j) => {
      const g = v > 10.4 ? 1 - kis((v - 10.4 - j * .07) / 1.35) : kis((v - 2.3 - j * .13) / 1.7); if (g <= 0) return null;
      const p = [yer[k.i * 4], .75, yer[k.i * 4 + 2]], c1 = yum(g * 2.4), uc = v > 10.4 ? yum((g - .22) / .78) : dur((g - .22) / .78), on = yum((v - 4.5) / 1) * (1 - yum((v - 10) / .6)), x = j - 2, ax = Math.abs(x);
      const he = dar ? (k.im ? ekr(0, -.4 + on * .02, 9 - on * 3.1) : ekr(x * (.33 + on * .05), -.39 + on * .03 - ax * .012, 9.6 + ax * .3 + on * 1.6)) : (k.im ? ekr(.45, .1, 8.6 - on * 2.75) : ekr(.45 + x * (.205 + on * .012), .1 - ax * .025, 8.8 + ax * .35 + on * 1.5));
      he[1] += Math.sin(mt * 1.1 + j * 1.7) * .03; const C = ara(top_(p, [0, 2.4, 0], c1), he, uc); C[1] += Math.sin(uc * Math.PI) * 1.1;
      const yan = (-x * .2 * (1 - on * .15) + hx * .1 + Math.sin(mt * .7 + j) * .02) * uc + (1 - uc) * uc * 2.2 * (j % 2 ? 1 : -1), rol = -x * .035, eg = hy * .06 * uc;
      const R0 = bir(ara([1, 0, 0], sag, uc)), U0 = bir(ara([0, 1, 0], yuk, uc)); let R = top_(R0.map(a => a * Math.cos(rol)), U0, Math.sin(rol)), U = top_(U0.map(a => a * Math.cos(rol)), R0, -Math.sin(rol)); const n = car(R, U); R = bir(top_(R.map(a => a * Math.cos(yan)), n, -Math.sin(yan))); U = bir(top_(U, n, eg));
      return { ...k, C, R, U, uc, on, yan, ic: uc < .02 }
    });
    const tekCiz = s => { gl.useProgram(TEK.p); tekU(TEK, s.C, s.R, s.U, 1); gl.uniform1i(TEK.u('T'), 0); gl.uniform1f(TEK.u('kat'), s.kat); gl.uniform1f(TEK.u('yan'), Math.sin(s.yan)); gl.uniform1f(TEK.u('im'), s.im ? kis((v - 5.2) / .95) : 0); gl.uniform1f(TEK.u('isik'), s.im ? 1 : 1 - .56 * s.on); const I = new Float32Array(12); if (s.im) (ISA[s.kat] || []).slice(0, 3).forEach((r, i) => I.set(r, i * 4)); gl.uniform4fv(TEK.u('I'), I); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4) };
    /* 1. alan */
    gl.bindFramebuffer(gl.FRAMEBUFFER, ms); gl.viewport(0, 0, pw, ph); gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.clearColor(...ZEMIN, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.bindVertexArray(vao); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D_ARRAY, dT);
    gl.useProgram(YER.p); gl.uniformMatrix4fv(YER.u('M'), false, M); gl.uniform3f(YER.u('goz'), ...goz); gl.uniform1f(YER.u('dalga'), dal); gl.uniform1f(YER.u('g'), yum(kur * 1.6 - .6)); gl.uniform1f(YER.u('sonuk'), .35 * od); gl.uniform1fv(YER.u('B'), BEL.map(n => n / 2 * SIK)); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    let F = [0, 0]; if (fhg > .01) { const y = bir(cik(ekr(hx, hy, 1), goz)), k = (.7 - goz[1]) / y[1]; F = [goz[0] + y[0] * k, goz[2] + y[2] * k] }
    gl.useProgram(ALAN.p); gl.uniform1i(ALAN.u('T'), 0); gl.uniformMatrix4fv(ALAN.u('M'), false, M); gl.uniform1f(ALAN.u('t'), mt); gl.uniform1f(ALAN.u('kur'), kur); gl.uniform1f(ALAN.u('dalga'), dal); gl.uniform3f(ALAN.u('fare'), F[0], F[1], fhg * (1 - od)); gl.uniform3f(ALAN.u('goz'), ...goz); gl.uniform1f(ALAN.u('sonuk'), .35 * od); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, N);
    SY.forEach(s => s?.ic && tekCiz(s));
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, ms); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, hed[0].f); gl.blitFramebuffer(0, 0, pw, ph, 0, 0, pw, ph, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    /* 2. bulanıklık */
    gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(bosV); gl.useProgram(BUL.p); gl.uniform1i(BUL.u('A'), 1); gl.activeTexture(gl.TEXTURE1);
    const [A, B1, B2] = hed; gl.viewport(0, 0, B1.w, B1.h);[[A, B1, 1, 0], [B1, B2, 0, 1], [B2, B1, 1.9, 0], [B1, B2, 0, 1.9]].forEach(([k, h, x, y]) => { gl.bindFramebuffer(gl.FRAMEBUFFER, h.f); gl.bindTexture(gl.TEXTURE_2D, k.t); gl.uniform2f(BUL.u('y'), x / B1.w, y / B1.h); gl.drawArrays(gl.TRIANGLES, 0, 3) });
    /* 3. ekran */
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, pw, ph); gl.useProgram(BIR.p); gl.bindTexture(gl.TEXTURE_2D, A.t); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, B2.t); gl.uniform1i(BIR.u('A'), 1); gl.uniform1i(BIR.u('B'), 2); gl.uniform1f(BIR.u('odak'), od * .92); gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(vao); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    [0, 4, 1, 3, 2].forEach(j => { const s = SY[j]; if (!s || s.ic) return; gl.useProgram(GOL.p); tekU(GOL, top_(top_(s.C, yuk, -.09), sag, .03), s.R, s.U, 1.7); gl.uniform1f(GOL.u('guc'), .8 * s.uc); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); tekCiz(s) });
    if (ilkKare) { ilkKare = false; kok.classList.add('hazir') } iste()
  }
  const iste = () => { if (!bek && gorun && !document.hidden && !sakin) { bek = true; requestAnimationFrame(kare) } };
  kok.addEventListener('pointermove', e => { if (e.pointerType == 'touch') return; const r = c.getBoundingClientRect(); fx = (e.clientX - r.left) / r.width * 2 - 1; fy = 1 - (e.clientY - r.top) / r.height * 2; fg = 1 }); kok.addEventListener('pointerleave', () => { fg = 0; fx = fy = 0 });
  new IntersectionObserver(([e]) => { gorun = e.isIntersecting; son = 0; iste() }).observe(c); document.addEventListener('visibilitychange', () => { son = 0; iste() });
  new ResizeObserver(() => { olc(); if (sakin) requestAnimationFrame(kare) }).observe(c); c.addEventListener('webglcontextlost', () => { gorun = false; yedek() }); if (sakin) requestAnimationFrame(kare); else iste()
}
