# Prépare les personnages : corps, visages, coiffures et vêtements MakeHuman (CC0) -> pièces du jeu
from mh import *
from PIL import Image, ImageFilter
import sys
TEX=R+'textures/'
lis=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
# ---------- Corps de référence ----------
def un(sexe,race='caucasian',age='young',**k):
    return corps({f'macrodetails/{race}-{sexe}-{age}':1,f'macrodetails/universal-{sexe}-{age}-averagemuscle-averageweight':1,**{a:b for a,b in k.get('plus',{}).items()}})
DOUX={'mouth/mouth-angles-up':.55,'eyebrows/eyebrows-angle-down':.0,'eyebrows/eyebrows-trans-up':.35,'mouth/mouth-scale-horiz-incr':.15}
Hm,Hf=un('male',plus=DOUX),un('female',plus={**DOUX,'eyebrows/eyebrows-trans-up':.6,'mouth/mouth-lowerlip-volume-incr':.3,'mouth/mouth-upperlip-volume-incr':.3,'cheek/l-cheek-volume-incr':.25,'cheek/r-cheek-volume-incr':.25})
# ---------- Os du jeu ----------
D=np.array([.375,-.927,0]);D/=np.linalg.norm(D); EP=np.array([.180,1.435,-.012]);CO=EP+np.array([.375,-.927,0])*.285;PO=CO+np.array([.375*.255,-.927*.255,.016])
m_=lambda p:np.array([-p[0],p[1],p[2]])
def groupe(n):
    c=n.split('.')[0]; d=n.endswith('.R')
    if c in('root','spine05','pelvis'): return 0
    if c.startswith(('spine','clavicle','shoulder','breast')): return 1
    if c.startswith('upperarm'): return 6 if d else 3
    if c.startswith('lowerarm'): return 7 if d else 4
    if c.startswith(('wrist','metacarpal','finger')): return 8 if d else 5
    if c.startswith('upperleg'): return 12 if d else 9
    if c.startswith('lowerleg'): return 13 if d else 10
    if c.startswith(('foot','toe')): return 14 if d else 11
    return 2
G=np.array([groupe(b['name']) for b in BM['bones']]); NV=len(P0); W=np.zeros((NV,15)); rep=np.repeat(np.arange(NV),np.diff(BA['wOff'].astype(int))); np.add.at(W,(rep,G[BA['wBone']]),BA['wVal']); W/=np.maximum(W.sum(1,keepdims=True),1e-9)
def rot(a,b):
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b);v=np.cross(a,b);c=a@b;K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]);return np.eye(3)+K+K@K/(1+c)
def segment(a,b,A,B,s):   # envoie le segment ab sur AB, épaisseur s
    d=(b-a);L=np.linalg.norm(d);u=d/L;k=np.linalg.norm(B-A)/L;M=rot(d,B-A)@(s*np.eye(3)+(k-s)*np.outer(u,u));return M,A-M@a
def reposer(P,sexe):
    """Renvoie une fonction qui amène un point MakeHuman (avec ses poids) dans la pose de repos du jeu."""
    J=lambda n:P[BM['joints'][n]].mean(0); f=sexe=='f'; E=.87; s=.1035 if not f else .1075; sx=.18/J('upperarm01.L____head')[0]; sz=s/(1+(E-1)*.5) if f else s; yh,ye=J('upperleg01.L____head')[1],J('upperarm01.L____head')[1]; sol=P[:13380,1].min(); ze=J('upperarm01.L____head')[2]
    def tronc(v): 
        y=v[:,1]; Y=np.where(y<yh,.91+(y-yh)*s,np.where(y<ye,.91+(y-yh)*(1.435-.91)/(ye-yh),1.435+(y-ye)*s)); w=lis(ye-.6,ye+.7,y); X=v[:,0]*(sx*(1-w)+w*(s if not f else s/E)); return np.stack([X,Y,(v[:,2]-ze)*sz-.012],1)
    def tete(v): y=v[:,1]; return np.stack([v[:,0]*s,1.435+(y-ye)*s,(v[:,2]-ze)*s-.024],1)
    T={0:tronc,1:tronc,2:tete}
    for c,q,o in(('.L',lambda p:p,(3,4,5,9,10,11)),('.R',m_,(6,7,8,12,13,14))):
        ep,co,po,do=J('upperarm01'+c+'____head'),J('lowerarm01'+c+'____head'),J('wrist'+c+'____head'),J('finger3-1'+c+'____head'); A=[segment(ep,co,q(EP),q(CO),s),segment(co,po,q(CO),q(PO),s),segment(po,do,q(PO),q(PO+np.array([.375,-.927,.10])*np.linalg.norm(do-po)*s/1.005),s)]
        ha,ge,ch=J('upperleg01'+c+'____head'),J('lowerleg01'+c+'____head'),J('foot'+c+'____head'); A+=[segment(ha,ge,q(np.array([.092,.91,0])),q(np.array([.10,.50,.012])),s*(1.0 if not f else 1.03)),segment(ge,ch,q(np.array([.10,.50,.012])),q(np.array([.10,.088,-.018])),s)]
        k=.088/(ch[1]-sol); A.append((np.diag([s,k,s]),q(np.array([.10,.088,-.018]))-np.diag([s,k,s])@ch))
        for g,(M,t) in zip(o,A): T[g]=lambda v,M=M,t=t:v@M.T+t
    return lambda V,w:sum(T[g](V)*w[:,g:g+1] for g in range(15))
def main_detendue(P):
    """Doigts resserrés et légèrement repliés, au lieu de la main grande ouverte du modèle."""
    P=P.copy(); J=lambda n:P[BM['joints'][n]].mean(0); nb=[b['name'] for b in BM['bones']]; w1=np.zeros((NV,len(nb))); np.add.at(w1,(rep,BA['wBone']),BA['wVal']); w1/=np.maximum(w1.sum(1,keepdims=True),1e-9); Q=P.copy()
    def ax(k,a): k=k/np.linalg.norm(k); K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
    for c in('.L','.R'):
        h=lambda f,i:J(f'finger{f}-{i}{c}____head'); mil=h(3,2)-h(3,1); mil/=np.linalg.norm(mil); large=h(2,1)-h(5,1); nor=np.cross(mil,large); nor/=np.linalg.norm(nor); 
        if nor[0]*(1 if c=='.L' else -1)>0: nor=-nor     # vers la paume, donc vers le corps
        for f in(2,3,4,5,1):
            d=h(f,2)-h(f,1); d/=np.linalg.norm(d); M,t=np.eye(3),np.zeros(3); axe=np.cross(mil if f>1 else d,nor)
            for i,a in((1,.30 if f>1 else .12),(2,.48 if f>1 else .20),(3,.34 if f>1 else .25)):
                p=h(f,i); R_=ax(axe,a*(1+.10*(f-3)) if f>1 else a)
                if i==1 and f>1: R_=R_@(np.eye(3)*.35+rot(d,mil)*.65)
                p2=M@p+t; M2=R_@M if i==1 else M@(np.linalg.inv(M)@(R_@M)); t2=p2-M2@p; M,t=M2,t2; k=nb.index(f'finger{f}-{i}{c}'); Q+=w1[:,k:k+1]*(P@M.T+t-P)
    return Q
RM,RF=reposer(Hm,'m'),reposer(Hf,'f'); Hm0,Hf0=Hm,Hf
Bm,Bf=RM(main_detendue(Hm),W),RF(main_detendue(Hf),W); print('tete male',Bm[:13380,1].max().round(3),'femme',Bf[:13380,1].max().round(3))
# ---------- Pièce : positions homme, écarts, poids, uv ----------
FB,TB=tris(BA); UVB=BA['uvs'].reshape(-1,2)
def poidsProxy(q): w=(W[q['ref']]*q['w'][...,None]).sum(1); w=np.maximum(w,0); return w/np.maximum(w.sum(1,keepdims=True),1e-9)
class Piece: pass
def piece(P,F,T,uv,w,morph):
    """Réunit positions et uv en sommets uniques. morph : liste d'écarts (n,3)."""
    cle=np.stack([F.ravel(),T.ravel()],1); U,inv=np.unique(cle,axis=0,return_inverse=True); p=Piece(); p.F=inv.reshape(-1,3); p.src=U[:,0]; p.P=P[U[:,0]]; p.N=normales(P,F)[U[:,0]]; p.uv=uv[U[:,1]].astype(float).copy(); p.W=w[U[:,0]]; p.M=[m[U[:,0]] for m in morph]; return p
def filtre(p,k):
    F=p.F[k]; u,inv=np.unique(F,return_inverse=True); p.F=inv.reshape(-1,3); 
    for n in('P','N','uv','W','src'): setattr(p,n,getattr(p,n)[u])
    p.M=[m[u] for m in p.M]; return p
def couper(p,f):
    """Garde la partie où f <= 0, coupe net au passage."""
    F=[];ext=[];n=len(p.P);d={}
    def mi(a,b):
        k=(min(a,b),max(a,b))
        if k not in d: a_,b_=k; d[k]=n+len(ext); ext.append((a_,b_,f[a_]/(f[a_]-f[b_])))
        return d[k]
    for t in p.F:
        i=[k for k in range(3) if f[t[k]]<=0]
        if len(i)==3: F.append(t)
        elif len(i)==1: a,b,c=t[i[0]],t[(i[0]+1)%3],t[(i[0]+2)%3]; F.append([a,mi(a,b),mi(a,c)])
        elif len(i)==2: o=3-sum(i); a,b,c=t[o],t[(o+1)%3],t[(o+2)%3]; x,y=mi(a,b),mi(a,c); F+= [[x,b,c],[x,c,y]]
    e=np.array(ext) if ext else np.zeros((0,3)); a,b,t=e[:,0].astype(int),e[:,1].astype(int),e[:,2:3]
    for n_ in('P','N','uv','W'): v=getattr(p,n_); setattr(p,n_,np.concatenate([v,v[a]*(1-t)+v[b]*t]))
    p.src=np.concatenate([p.src,p.src[a]]); p.M=[np.concatenate([m,m[a]*(1-t)+m[b]*t]) for m in p.M]; p.F=np.array(F); return filtre(p,np.ones(len(p.F),bool))
def vetement(f,comp=None):
    a,b=proxy(f,Hm),proxy(f,Hf); w=poidsProxy(a); A,B=RM(a['V'],w),RF(b['V'],w); F,T=a['F'],a['T']
    if comp is not None:
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components as cc
        n=len(A); l=cc(coo_matrix((np.ones(len(F)*2),(F[:,[0,1]].ravel(),F[:,[1,2]].ravel())),shape=(n,n)))[1]; lab=l[F[:,0]]; k=np.isin(lab,comp); F,T=F[k],T[k]
    p=piece(A,F,T,a['uv'],w,[B-A]); p.lab=None
    if comp is not None: p.lab=l[p.src]
    p.NF=normales(B,F)[p.src]; return p
def cadre(p,marge=.012,zone=(0,0,1,1)):
    """Cadre les uv de la pièce dans la zone de sa couche ; renvoie la fenêtre d'origine."""
    a,b=p.uv.min(0),p.uv.max(0); z0,z1=np.array(zone[:2]),np.array(zone[2:]); e=marge; p.fen=(a,b,z0,z1); p.uv=z0+(z1-z0)*(e+(p.uv-a)/(b-a)*(1-2*e)); return p
def image(nom,fen,N,marge=.012,mode='RGB'):
    """Découpe l'image d'origine selon la fenêtre d'une pièce, à la taille de la zone."""
    a,b,z0,z1=fen; im=Image.open(TEX+nom); im=im.convert("RGBA").convert(mode) if im.mode=="P" else im.convert(mode); w,h=im.size; d=(b-a)*marge/(1-2*marge); a_,b_=a-d,b+d; L,H=int(round((z1-z0)[0]*N)),int(round((z1-z0)[1]*N)); q=im.transform((L*2,H*2),Image.EXTENT,(a_[0]*w,(1-b_[1])*h,b_[0]*w,(1-a_[1])*h),Image.BICUBIC).resize((L,H),Image.LANCZOS) if L*3>(b_-a_)[0]*w else im.crop(tuple(int(v) for v in(a_[0]*w,(1-b_[1])*h,b_[0]*w,(1-a_[1])*h))).resize((L,H),Image.LANCZOS); return np.asarray(q).astype(float)/255
def trame(p,val,N,dil=6):
    """Peint une valeur par sommet dans l'espace uv (N x N, ligne 0 en haut). Renvoie image et masque."""
    I=np.zeros((N,N,val.shape[1]));M=np.zeros((N,N),bool); X=p.uv[:,0]*N-.5; Y=(1-p.uv[:,1])*N-.5
    for t in p.F:
        x,y=X[t],Y[t]; x0,x1,y0,y1=max(0,int(np.floor(x.min()))),min(N-1,int(np.ceil(x.max()))),max(0,int(np.floor(y.min()))),min(N-1,int(np.ceil(y.max())))
        d=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
        if abs(d)<1e-9 or x1<x0 or y1<y0: continue
        gx,gy=np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1)); a=((y[1]-y[2])*(gx-x[2])+(x[2]-x[1])*(gy-y[2]))/d; b=((y[2]-y[0])*(gx-x[2])+(x[0]-x[2])*(gy-y[2]))/d; c=1-a-b; k=(a>=-.02)&(b>=-.02)&(c>=-.02)
        if k.any(): I[gy[k],gx[k]]=a[k][:,None]*val[t[0]]+b[k][:,None]*val[t[1]]+c[k][:,None]*val[t[2]]; M[gy[k],gx[k]]=True
    for _ in range(dil): I,M=etaler(I,M)
    return I,M
def etaler(I,M):
    s=np.zeros_like(I);n=np.zeros(M.shape)
    for dx,dy in((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)):
        m=np.roll(M,(dy,dx),(0,1)); s+=np.roll(I,(dy,dx),(0,1))*m[...,None]; n+=m
    k=~M&(n>0); I=I.copy(); I[k]=s[k]/n[k][:,None]; return I,M|k
