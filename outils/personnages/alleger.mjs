import fs from 'fs';import{MeshoptSimplifier as S}from'./node_modules/meshoptimizer/index.js';await S.ready;S.useExperimentalFeatures=true;
const R=JSON.parse(fs.readFileSync('brut.json')),plans=JSON.parse(fs.readFileSync('plans.json'));
const B={tete:[2600,620,130],tshirt:[1500,420,90],debardeur:[1200,360,80],pull:[1700,480,90],veste:[2200,560,110],manteau:[2200,560,110],pantalon:[1300,400,90],short:[800,260,60],jupe:[500,200,50],chaussures:[900,240,50],mains:[1000,240,48],bras:[900,220,48],torse:[1400,420,90],jambes:[1000,280,60],court:[1300,420,110],long:[1500,480,110],chignon:[1500,460,110],queue:[1600,480,110],boucles:[1300,420,120],casquette:[1000,300,60],bonnet:[1000,300,60],paille:[1000,300,60],casque:[1100,320,60],lunettes:[420,120,40],sacdos:[1000,300,60]};
const H={pieces:{},...plans},buf=[];let off=0;const put=(T)=>{while(off%4){buf.push(Buffer.alloc(1));off++}const o=off,b=Buffer.from(T.buffer,T.byteOffset,T.byteLength);buf.push(b);off+=b.length;return o};
for(const n in R){const r=R[n],k=r.pas,V=new Float32Array(r.v),nv=V.length/k,P=new Float32Array(nv*3),A=new Float32Array(nv*5);for(let i=0;i<nv;i++){for(let c=0;c<3;c++)P[i*3+c]=V[i*k+c];for(let c=0;c<5;c++)A[i*5+c]=V[i*k+3+c]}
 const L=[];let src=new Uint32Array(r.i);const poil=r.mat==='poil';
 for(let l=0;l<3;l++){const cible=Math.min(B[n][l]*3,src.length);let ix=src;if(cible<src.length)ix=S.simplifyWithAttributes(src,P,3,A,5,n==='tete'?[.35,.35,.35,.6,.6]:[.25,.25,.25,.4,.4],null,cible,1,poil||n==='chaussures'||l?['Prune']:n==='tete'?[]:['LockBorder'])[0];
  if(cible<src.length&&ix.length>cible*1.25||!ix.length){ix=S.simplifyWithAttributes(src,P,3,A,5,[.1,.1,.1,.1,.1],null,cible,1,['Prune','Permissive'])[0]}
  for(let e=1;(ix.length>cible*1.4||ix.length<cible*.4)&&e<6;e++){const g=S.simplifySloppy(e%2?src:new Uint32Array(r.i),P,3,null,Math.round(cible*(.7+.3*e)/3)*3,1)[0];if(g.length>cible*.4)ix=g}
  if(ix.length>300)src=ix;
  const m=new Map(),o=[];const I=new Uint16Array(ix.length);for(let j=0;j<ix.length;j++){let q=m.get(ix[j]);if(q===undefined){m.set(ix[j],q=o.length);o.push(ix[j])}I[j]=q}
  const q=o.length,nm=r.nm,pos=new Int16Array(q*(3+3*nm)),nor=new Int8Array(q*3),uv=new Uint16Array(q*2),os=new Uint8Array(q*6);
  o.forEach((s,j)=>{const a=s*k;for(let c=0;c<3;c++){pos[j*3+c]=Math.round(V[a+c]/2.2*32767);nor[j*3+c]=Math.round(V[a+3+c]*127);os[j*6+c]=V[a+8+c];os[j*6+3+c]=Math.round(V[a+11+c]*255)}for(let c=0;c<2;c++)uv[j*2+c]=Math.round(Math.min(1,Math.max(0,l===2&&r.plat?r.plat[s*2+c]:V[a+6+c]))*65535);for(let d=0;d<nm;d++)for(let c=0;c<3;c++)pos[q*3*(d+1)+j*3+c]=Math.round(V[a+14+d*3+c]/.2*32767)});
  L.push([q,I.length,put(pos),put(nor),put(uv),put(os),put(I)])}
 H.pieces[n]={mat:r.mat,c:r.c,nm:r.nm,L};console.log(n,L.map(l=>l[1]/3+'/'+l[0]).join('  '))}
const h=Buffer.from(JSON.stringify(H));const e=Buffer.alloc(4);e.writeUInt32LE(h.length);const pad=Buffer.alloc((4-h.length%4)%4,32);e.writeUInt32LE(h.length+pad.length);fs.writeFileSync('personnages.bin',Buffer.concat([e,h,pad,...buf]));console.log(off);
