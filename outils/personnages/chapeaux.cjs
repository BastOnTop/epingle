const fs=require('fs'),BEAU=true;const borne=(x,a,b)=>Math.min(b,Math.max(a,x)),lisse=(a,b,x)=>{const t=borne((x-a)/(b-a),0,1);return t*t*(3-2*t)},melange=(a,b,t)=>a+(b-a)*t;
const src=fs.readFileSync('anc_formes.txt','utf8').split('\n');
const code=src.join('\n');
const THREE={BufferGeometry:class{constructor(){this.a={}}setAttribute(n,v){this.a[n]=v}setIndex(i){this.i=i}},Float32BufferAttribute:class{constructor(v){this.v=v}},BufferAttribute:class{constructor(v){this.v=v}}};
const f=new Function('BEAU','borne','lisse','melange','THREE',code+`
 // casquette redessinée : calotte plus basse, visière longue et galbée
 COIFFURES.casquette=(x,y,z)=>{let d=sx(ell(x,y,z,0,1.700,-.014,.0890,.088,.109),1.702-y,.006);const v=sx(ell(x,y,z,0,1.704,.090,.078,.30,.108),Math.abs(y-1.708+z*.16+x*x*3.2-.010)-.0035,.003);d=Math.min(d,sx(v,.055-z,.004));return Math.min(d,L3(x,y-1.788,z+.014)-.006);};
 COIFFURES.casque=(x,y,z)=>{let d=sx(ell(x,y,z,0,1.708,-.016,.099,.107,.120),1.700-y,.006);d=Math.min(d,sx(ell(x,y,z,0,1.704,.055,.092,.30,.112),Math.abs(y-1.703+z*.05)-.004,.003));for(const e of[0,.034,-.034])d=sm(d,sx(ell(x,y,z,0,1.710,-.016,.104,.111,.125),Math.max(Math.abs(x-e)-.006,1.73-y),.004),.004);return d;};
 COIFFURES.bonnet=(x,y,z)=>{const a=Math.atan2(x,z+.01);let d=sx(ell(x,y,z,0,1.704,-.024,.0835,.104,.106),1.690-y+z*.14,.008);d+=Math.sin(a*30)*.0009+Math.sin(y*70+z*30+Math.sin(x*30))*.0012;const r=sx(ell(x,y,z,0,1.68,-.020,.0875,.30,.1085),Math.abs(y-1.700+z*-.14)-.022,.010);return sm(d,r+Math.sin(a*42)*.0011,.004);};
 return {COIFFURES,lunettes,sacDos,mailler};`)(BEAU,borne,lisse,melange,THREE);
const BT=[-.24,1.36,-.26,.24,1.86,.26],O={};
const go=(n,g,b,h,o)=>{const m=f.mailler(g,b,h,o);O[n]={P:Array.from(m.a.position.v),N:Array.from(m.a.normal.v),F:m.i}};
go('casquette',f.COIFFURES.casquette,BT,.0042,[2]);go('bonnet',f.COIFFURES.bonnet,BT,.0042,[2]);go('paille',f.COIFFURES.paille,BT,.0046,[2]);go('casque',f.COIFFURES.casque,BT,.0042,[2]);
go('lunettes',f.lunettes,[-.10,1.63,-.03,.10,1.70,.13],.0022,[2]);go('sacdos',(x,y,z)=>{const e=(a,b,c,p,q,r)=>{const u=x-a,v=y-b,w=z-c,k0=Math.hypot(u/p,v/q,w/r),k1=Math.hypot(u/p/p,v/q/q,w/r/r);return k0*(k0-1)/Math.max(k1,1e-6)},m=(a,b,k)=>{const h=Math.max(k-Math.abs(a-b),0)/k;return Math.min(a,b)-h*h*k*.25};return m(m(e(0,1.25,-.215,.150,.215,.095),e(0,1.15,-.285,.112,.095,.045),.03),e(0,1.42,-.21,.085,.05,.06),.02)},[-.20,.98,-.36,.20,1.52,.05],.008,[1]);
fs.writeFileSync('chapeaux.json',JSON.stringify(O));for(const n in O)console.log(n,O[n].F.length/3);
