/* ikonlar 24x24; bl sınıfı sırayla yanıp söner */
const I=(()=>{const b=(i,s)=>s.replace('/>',` class="bl" style="--d:${i*.3}s"/>`),ç='fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"';
return {
belge:`<g ${ç}><path d="M8 3h9l3 3v12H8z"/><path d="M5 6v15h12"/>${b(0,'<path d="M11 9h6"/>')}${b(1,'<path d="M11 12h6"/>')}${b(2,'<path d="M11 15h4"/>')}</g>`,
parca:[0,1,2,3,4,5,6,7,8].map(i=>b(i%5,`<rect x="${3+i%3*6.4}" y="${4+(i/3|0)*5.8}" width="5.2" height="4.4" rx="1" fill="currentColor"/>`)).join(''),
vektor:`<path d="M4 20V4M4 20h16" ${ç}/>`+[[8,15],[11,8],[14,13],[18,6],[17,16]].map((p,i)=>b(i,`<circle cx="${p[0]}" cy="${p[1]}" r="1.9" fill="currentColor"/>`)).join(''),
dizin:`<g ${ç}><ellipse cx="12" cy="5.5" rx="8" ry="2.8"/><path d="M4 5.5v13c0 1.6 3.6 2.8 8 2.8s8-1.2 8-2.8v-13"/>${b(1,'<path d="M4 12c0 1.6 3.6 2.8 8 2.8s8-1.2 8-2.8"/>')}</g>`,
soru:`<g ${ç}><circle cx="8" cy="9" r="3.2"/><path d="M2.5 20c0-4 2.3-6 5.5-6s5.5 2 5.5 6"/><path d="M14 3h7.5v6H18l-2 2.2V9h-2z"/></g>`,
ara:`<g ${ç}><circle cx="10.5" cy="10.5" r="6.3"/><path d="M15.3 15.3 21 21"/>${b(0,'<path d="M8 10.5h5"/>')}</g>`,
birles:`<g ${ç}><path d="M3 5c6 0 6 7 11 7M3 19c6 0 6-7 11-7"/><path d="M14 12h7M18 9l3 3-3 3"/></g>`,
llm:`<path d="M12 2.5l2.2 6.3 6.3 2.2-6.3 2.2L12 19.500l-2.200-6.300L3.500 11l6.300-2.200z" fill="currentColor"/>${b(1,'<circle cx="19.5" cy="18.5" r="1.8" fill="currentColor"/>')}${b(3,'<circle cx="5" cy="19" r="1.4" fill="currentColor"/>')}`,
agac:`<path d="M12 7v3M12 10H5v4M12 10v4M12 10h7v4" ${ç}/><rect x="9" y="2.500" width="6" height="4.500" rx="1.200" fill="currentColor"/>`+[2.5,9.5,16.5].map((x,i)=>b(i*2,`<rect x="${x}" y="15" width="5" height="5" rx="1.200" fill="currentColor"/>`)).join(''),
graf:`<path d="M6 6l12 3M6 6l3 12M18 9l-9 9M18 9l1 9M9 18h10" ${ç}/>`+[[6,6],[18,9],[9,18],[19,18]].map((p,i)=>b(i*1.500,`<circle cx="${p[0]}" cy="${p[1]}" r="2.700" fill="currentColor"/>`)).join(''),
ajan:`<g ${ç}><rect x="4" y="8" width="16" height="11" rx="3"/><path d="M12 8V4"/>${b(0,'<path d="M9 13v1.500"/>')}${b(0,'<path d="M15 13v1.500"/>')}</g><circle cx="12" cy="3.500" r="1.600" fill="currentColor"/>`,
goz:`<g ${ç}><path d="M2 12c3-5 6.500-7 10-7s7 2 10 7c-3 5-6.500 7-10 7S5 17 2 12z"/></g>${b(1,'<circle cx="12" cy="12" r="3.200" fill="currentColor"/>')}`,
sirala:`<g ${ç}><path d="M7 4v16M3.500 16.500 7 20l3.500-3.500"/>${b(0,'<path d="M14 6h7"/>')}${b(1,'<path d="M14 12h5"/>')}${b(2,'<path d="M14 18h3"/>')}</g>`,
sayfa:`<g ${ç}><path d="M6 3h9l4 4v14H6z"/>${b(1,'<path d="M9 14l2.500 2.500L16 11.500"/>')}</g>`,
cevap:`<g ${ç}><path d="M3 4h18v12h-9l-5 4.500V16H3z"/>${b(0,'<path d="M7 8.500h10"/>')}${b(1,'<path d="M7 12h6"/>')}</g>`};
})();
