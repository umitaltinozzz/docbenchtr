/* Giriş sahnesi: 3.866 sayfa, 20 belge. Her kart bir sayfa, her sıra bir belge. Kitaplık kullanmaz, WebGL2. */
function sahne(kok, BEL) {
  const c = kok.querySelector('canvas'), yazi = kok.querySelector('#yazi'), durum = kok.querySelector('#durum'), dug = [...kok.querySelectorAll('[data-soru]')];
  const sakin = matchMedia('(prefers-reduced-motion:reduce)').matches, gl = c.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
  const N = BEL.reduce((a, b) => a + b, 0), ZEMIN = [.031, .078, .153];
  if (!gl) { yazi.textContent = dug[0].textContent; durum.textContent = ''; kok.classList.add('yedek'); return }
  const SAYFA = `
  float h(float n){return fract(sin(n*91.345)*47453.13);}
  vec4 sayfa(vec2 u,float s,float im,float net){
    if(u.x+u.y>1.82)discard;
    vec3 k=vec3(.93,.955,.99);
    if(u.x>.82&&u.y>.82)k=vec3(.66,.75,.88);
    float r=floor((1.-u.y)*17.),f=fract((1.-u.y)*17.),en=r==1.?.5:(h(r+s*17.)>.82?.0:.62+.24*h(r*3.1+s));
    if(r>1.&&r<3.)en=0.;
    float ic=step(.1,u.x)*step(1.,r)*step(r,15.);
    float yk=step(7.,r)*step(r,8.)*ic*step(u.x,.1+im*(r<8.?.8:min(.8,im*.62)))*step(.02,im);
    k=mix(k,vec3(1.,.85,.23),yk);
    float ince=r==1.?smoothstep(.12,.2,f)*smoothstep(.95,.87,f):smoothstep(.34,.4,f)*smoothstep(.72,.66,f);
    k=mix(k,r==1.?vec3(.11,.37,.82):yk>.5?vec3(.06,.13,.22):vec3(.6,.68,.79),ic*ince*step(u.x,.1+en)*net);
    return vec4(k,1.);
  }`;
  const prog = (v, f) => { const p = gl.createProgram(); [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]].forEach(([t, s]) => { const o = gl.createShader(t); gl.shaderSource(o, '#version 300 es\nprecision highp float;' + s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(o)); gl.attachShader(p, o) }); gl.bindAttribLocation(p, 0, 'q'); gl.bindAttribLocation(p, 1, 'yer'); gl.linkProgram(p); const n = {}; return { p, u: a => n[a] ??= gl.getUniformLocation(p, a) } };
  const ALAN = prog(`
  in vec2 q;in vec4 yer;uniform mat4 M;uniform float t,kur,dalga;uniform vec3 fare;uniform vec3 goz;out vec2 u;out float s,parla,uz;
  float h(float n){return fract(sin(n*12.9898)*43758.5453);}
  void main(){
    float a=yer.w,g=clamp(kur*1.9-h(a)*.55-length(yer.xz)*.016,0.,1.);g=1.-pow(1.-g,4.);
    float aci=h(a+3.)*6.283+t*.25,y=14.+h(a+5.)*16.;
    vec3 da=vec3(cos(aci)*(10.+h(a+1.)*26.),y-8.,sin(aci)*(10.+h(a+2.)*22.));
    vec3 k=vec3(yer.x+(h(a+21.)-.5)*.07,(h(a+23.)-.5)*.13+step(.965,h(a+31.))*.22+.12*sin(yer.x*.42+t*.9)+.12*sin(yer.z*.35-t*.7),yer.z);
    float d=(yer.x*.55+yer.z+26.)-dalga;parla=exp(-d*d*.28)*step(.98,g);
    float m=fare.z*exp(-dot(yer.xz-fare.xy,yer.xz-fare.xy)*.22);
    k.y+=parla*1.15+m*.95;parla=max(parla,m*.55);
    vec3 p=mix(da,k,g);
    float e=(1.-g)*(h(a+7.)*9.+t*.6)+.13+h(a+27.)*.09,b=(1.-g)*h(a+9.)*6.;
    vec3 v=vec3((q.x-.5)*.95,q.y*1.3,0.);
    v=vec3(v.x,v.y*cos(e),-v.y*sin(e));v=vec3(v.x*cos(b)+v.z*sin(b),v.y,-v.x*sin(b)+v.z*cos(b));
    p+=v;u=q;s=a;uz=distance(p,goz);gl_Position=M*vec4(p,1.);
  }`, `
  in vec2 u;in float s,parla,uz;uniform vec3 zemin;uniform float sonuk;out vec4 o;${SAYFA}
  void main(){vec4 k=sayfa(u,floor(s)*.013,0.,smoothstep(46.,24.,uz)*.8);
    float ton=.72+.36*fract(sin(s*7.13)*4375.85);vec3 r=k.rgb*(.2+.9*pow(u.y,3.))*ton*vec3(.9,.97,1.06);
    r=mix(r,mix(vec3(.12,.42,1.),vec3(.72,.86,1.),u.y*u.y),parla*.85);
    r=mix(r,zemin,clamp((uz-20.)/40.,0.,.94));o=vec4(mix(r,zemin,sonuk*(1.-parla)),1.);}`);
  const TEK = prog(`in vec2 q;uniform mat4 M;uniform vec3 C,R,U;out vec2 u;void main(){u=q;gl_Position=M*vec4(C+R*(q.x-.5)*.95+U*(q.y-.5)*1.3,1.);}`,
    `in vec2 u;uniform float s,im,isik;out vec4 o;${SAYFA}void main(){vec4 k=sayfa(u,s,im,1.);o=vec4(mix(vec3(.05,.12,.23),k.rgb,isik),1.);}`);
  /* kartların yeri */
  const SIRA = BEL.length, ARA = 1.34, SIK = .066, yer = new Float32Array(N * 4), bas = []; let i = 0;
  BEL.forEach((n, b) => { bas.push(i); for (let j = 0; j < n; j++, i++)yer.set([(b - (SIRA - 1) / 2) * ARA, 0, (j - n / 2) * SIK, i], i * 4) });
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  const tam = (yv, d, n, b) => { gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW); gl.enableVertexAttribArray(yv); gl.vertexAttribPointer(yv, n, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(yv, b) };
  tam(0, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), 2, 0); tam(1, yer, 4, 1); gl.enable(gl.DEPTH_TEST);
  /* küçük vektör işleri */
  const cik = (a, b) => a.map((x, i) => x - b[i]), top_ = (a, b, k = 1) => a.map((x, i) => x + b[i] * k), car = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], nok = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], bir = a => { const u = Math.hypot(...a) || 1; return a.map(x => x / u) }, ara = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
  const kis = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x)), yum = x => { x = kis(x); return x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2 };
  let W, H, dar, fx = 0, fy = 0, hx = 0, hy = 0, fg = 0, fhg = 0, goz, sag, yuk, ile, tg, or, kx, ky, M;
  const olc = () => { const d = Math.min(devicePixelRatio || 1, 2); W = c.clientWidth; H = c.clientHeight; c.width = W * d; c.height = H * d; gl.viewport(0, 0, c.width, c.height); dar = W < 821 };
  function kamera(t, kur) {
    const a = -.5 + Math.sin(t * .09) * .1 + hx * .07, y = .47 - hy * .05 + (1 - kur) * .16, r = (dar ? 43 : 35) + (1 - kur) * 16;
    const hed = [0, 0, 0]; goz = [Math.sin(a) * Math.cos(y) * r, Math.sin(y) * r, Math.cos(a) * Math.cos(y) * r];
    ile = bir(cik(hed, goz)); sag = bir(car(ile, [0, 1, 0])); yuk = car(sag, ile); tg = Math.tan(.3); or = W / H; kx = dar ? 0 : .3; ky = dar ? -.42 : -.06;
    const f = 1 / tg, n = .5, z = 120, A = -(z + n) / (z - n), B = -2 * z * n / (z - n), V = [sag, yuk, ile.map(x => -x)], T = V.map(v => -nok(v, goz)), m = [];
    for (let k = 0; k < 4; k++) { const v = k < 3 ? [V[0][k], V[1][k], V[2][k]] : T; m.push(f / Math.max(or, .62) * v[0] - kx * v[2], f * (dar ? or / Math.max(or, .62) : 1) * v[1] - ky * v[2], A * v[2] + (k == 3 ? B : 0), -v[2]) }
    M = new Float32Array(m)
  }
  const ol = () => [1 / tg / Math.max(or, .62), 1 / tg * (dar ? or / Math.max(or, .62) : 1)];
  /* ekran noktasından dünya konumu: x ve y, −1 ile 1 arası; z, kameradan uzaklık */
  const ekr = (x, y, z) => { const [a, b] = ol(); return top_(top_(top_(goz, ile, z), sag, (x - kx) * z / a), yuk, (y - ky) * z / b) };
  let sec = [], no = 0, t0 = null, ilk = true, gorun = true, son = 0, kareNo = 0, bek = false, mt = 0;
  const yeni = () => { sec = [6, 9, 12, 15, 18].map((b, j) => { b -= no % 3; return { i: bas[b] + Math.floor(BEL[b] * (.3 + .13 * ((j * 2 + no) % 5))), im: j == 2 } }); dug.forEach((d, i) => d.ariaPressed = i == no % dug.length); no++ };
  function kare(z) {
    bek = false; if (!W) olc(); z /= 1000; if (t0 == null) { t0 = z; yeni() } mt += Math.min(.05, son ? z - son : 0); son = z;
    const gir = ilk ? 1.5 : 0, SON = 11.6 + gir; let u = z - t0; if (u > SON) { t0 = z; ilk = false; yeni(); u = 0 } if (sakin) { u = 7.5; mt = 4 }
    const kur = ilk && !sakin ? kis(u / 2.7) : 1, v = sakin ? u : u - (ilk ? 1.5 : 0);
    hx += (fx - hx) * .05; hy += (fy - hy) * .05; fhg += (fg - fhg) * .08; kamera(mt, 1 - Math.pow(1 - kur, 3));
    const s = dug[(no - 1) % dug.length].textContent; yazi.textContent = s.slice(0, Math.max(0, Math.ceil((v + .2) * 26)));
    durum.textContent = v < 1 ? '' : v < 3.3 ? `${N.toLocaleString('tr-TR')} sayfa taranıyor` : v < 5.3 ? '5 sayfa getirildi' : 'Kanıt bulundu'; durum.dataset.b = v >= 5.3 ? 1 : 0;
    gl.clearColor(...ZEMIN, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.bindVertexArray(vao);
    /* fare altındaki nokta */
    let F = [0, 0]; if (fhg > .01) { const y = bir(cik(ekr(hx, hy, 1), goz)), k = (.7 - goz[1]) / y[1]; F = [goz[0] + y[0] * k, goz[2] + y[2] * k] }
    gl.useProgram(ALAN.p); gl.uniformMatrix4fv(ALAN.u('M'), false, M); gl.uniform1f(ALAN.u('t'), mt); gl.uniform1f(ALAN.u('kur'), kur); gl.uniform1f(ALAN.u('dalga'), v < .9 || v > 4.4 ? -99 : (v - .9) * 19 - 4); gl.uniform3f(ALAN.u('fare'), F[0], F[1], fhg); gl.uniform3f(ALAN.u('goz'), ...goz); gl.uniform3f(ALAN.u('zemin'), ...ZEMIN);
    gl.uniform1f(ALAN.u('sonuk'), .45 * yum((v - 3) / 1.2) * (1 - yum((v - 9.6) / 1.2))); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, N);
    /* beş sayfa */
    gl.useProgram(TEK.p); gl.uniformMatrix4fv(TEK.u('M'), false, M);
    sec.forEach((k, j) => {
      const g = kis((v - 2.3 - j * .17) / 1.75) * (v > 9.5 ? 0 : 1) + (v > 9.5 ? 1 - kis((v - 9.5 - j * .08) / 1.3) : 0); if (g <= 0) return;
      const p = [yer[k.i * 4], .75, yer[k.i * 4 + 2]], cik1 = yum(g * 2.4), uc = yum((g - .22) / .78), on = k.im ? yum((v - 4.5) / .8) * (1 - yum((v - 9.2) / .5)) : 0, x = j - 2;
      const he = dar ? ekr(x * .335, -.31 - Math.abs(x) * .025 + on * .03, 9.6 - on * 3 + Math.abs(x) * .15) : ekr(.47 + x * .205, .04 - Math.abs(x) * .05 + on * .03, 9 - on * 2.5 + Math.abs(x) * .15);
      he[1] += Math.sin(mt * 1.3 + j) * .04; const yol = top_(p, [0, 2.6, 0], cik1), C = ara(yol, he, uc); C[1] += Math.sin(uc * Math.PI) * 1.6;
      const eg = -x * .07 * (1 - on), R1 = top_(sag.map(a => a * Math.cos(eg)), yuk, Math.sin(eg)), U1 = top_(yuk.map(a => a * Math.cos(eg)), sag, -Math.sin(eg)), don = (1 - uc) * uc * 3 * (j % 2 ? 1 : -1);
      let R = bir(ara([1, 0, 0], R1, uc)), U = bir(ara([0, 1, 0], U1, uc)); R = bir(top_(R, ile, don));
      gl.uniform3f(TEK.u('C'), ...C); gl.uniform3f(TEK.u('R'), ...R); gl.uniform3f(TEK.u('U'), ...U); gl.uniform1f(TEK.u('s'), (j + 1) * 1.7 + no); gl.uniform1f(TEK.u('im'), k.im ? kis((v - 5.1) / .9) : 0); gl.uniform1f(TEK.u('isik'), k.im ? 1 : 1 - .5 * yum((v - 4.6) / .8) * (1 - yum((v - 9.2) / .5)));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
    });
    if (!kareNo++) kok.classList.add('hazir'); iste()
  }
  const iste = () => { if (!bek && gorun && !document.hidden && !sakin) { bek = true; requestAnimationFrame(kare) } };
  kok.addEventListener('pointermove', e => { if (e.pointerType == 'touch') return; const r = c.getBoundingClientRect(); fx = (e.clientX - r.left) / r.width * 2 - 1; fy = 1 - (e.clientY - r.top) / r.height * 2; fg = 1 }); kok.addEventListener('pointerleave', () => { fg = 0; fx = fy = 0 });
  dug.forEach((d, i) => d.onclick = () => { no = i; ilk = false; t0 = null; if (sakin) requestAnimationFrame(kare); else iste() });
  new IntersectionObserver(([e]) => { gorun = e.isIntersecting; son = 0; iste() }).observe(c); document.addEventListener('visibilitychange', () => { son = 0; iste() });
  new ResizeObserver(() => { olc(); if (sakin) requestAnimationFrame(kare) }).observe(c); c.addEventListener('webglcontextlost', () => { gorun = false; kok.classList.add('yedek') }); requestAnimationFrame(kare)
}
