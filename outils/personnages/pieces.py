from cuire import *
rng=np.random.default_rng(4)
def bruit(p,g=0):
    i=np.floor(p).astype(np.int64);f=p-i;f=f*f*(3-2*f);h=lambda a:(np.sin(a[...,0]*127.1+a[...,1]*311.7+a[...,2]*74.7+g)*43758.5453)%1; r=0
    for c in np.ndindex(2,2,2):
        c=np.array(c); r=r+h(i+c)*np.prod(np.where(c,f,1-f),-1)
    return r
S={}   # nom -> piece ; couche -> image (N,N,4)
C={}
# ---------- Tête ----------
k=(FB<13380).all(1)
u=UVB[TB]; ile=(u[...,0].min(1)>.638)&(u[...,1].min(1)>.145)&k
cou=k&~ile&(Bm[FB][...,1].min(1)>1.43)&(abs(Bm[FB][...,0]).max(1)<.105)&(Bm[FB][...,1].min(1)>1.455-.0)&(W[FB][...,2].max(1)>.0)&(u[...,1].min(1)>.14)&(u[...,0].max(1)<.76)
p0=np.array([Bm[:,0]*0]);
UV2=np.concatenate([UVB,np.zeros((NV,2))]); T2=TB.copy(); T2[cou]=FB[cou]+len(UVB)
bord=np.unique(FB[ile]); bas=bord[(Bm[bord,1]<1.60)]; uvde=np.zeros((NV,2)); uvde[FB[ile].ravel()]=UVB[TB[ile].ravel()]
from scipy.spatial import cKDTree
# le bas du cou prolonge la peau du haut du cou (peau unie)
q=np.array([[abs(x),y,z] for x,y,z in Bm[bas]]); cible_=np.unique(FB[cou]); _,j=cKDTree(Bm[bas]*[1,.15,1]).query(Bm[cible_]*[1,.15,1]); UV2[len(UVB)+cible_]=uvde[bas[j]]
def variante(P,sexe='m'): 
    f=RM if sexe=='m' else RF; return f(P,W)
SK_=(W[:,2]>.95)&(np.arange(NV)<13380)&(Bm[:,1]>1.66)
def propre(P):   # la même tête, recalée sur le crâne de référence
    d=reposer(P,'m')(P,W)-RM(Hm,W); return d-d[SK_].mean(0)
def deplace(P): return reposer(P,'m')(P,W)[SK_].mean(0)-Bm[SK_].mean(0)
cr=lambda r,a='young':corps({f'macrodetails/{r}-male-{a}':1,'macrodetails/universal-male-young-averagemuscle-averageweight':1,**DOUX})
def ecart(plus): return propre(corps({'macrodetails/caucasian-male-young':1,'macrodetails/universal-male-young-averagemuscle-averageweight':1,**DOUX,**plus}))
race=lambda r,a='young':propre(cr(r,a))
masque=lis(1.60,1.625,Bm[:,1])*0+1; av=lis(1.47,1.56,Bm[:,1])[:,None]*(1-lis(1.745,1.785,Bm[:,1])[:,None]*.8)
M_=[Bf-Bm,race('african')*av,race('asian')*av,race('caucasian','old')*av,
 ecart({'nose/nose-scale-horiz-incr':.5,'nose/nose-hump-incr':.5,'chin/chin-width-incr':.6,'chin/chin-bones-incr':.4,'nose/nose-scale-vert-incr':.4})*av,
 ecart({'head/head-fat-incr':.45,'nose/nose-point-up':.5,'cheek/l-cheek-volume-incr':.5,'cheek/r-cheek-volume-incr':.5,'mouth/mouth-scale-horiz-incr':.4,'eyebrows/eyebrows-trans-up':.4} if 'eyebrows/eyebrows-trans-up' in TM['targets'] else {'head/head-fat-incr':.45,'nose/nose-point-up':.5,'cheek/l-cheek-volume-incr':.5,'cheek/r-cheek-volume-incr':.5})*av]
sel=ile|cou; Bn=normales(Bm,FB[k])
t=piece(Bm,FB[sel],T2[sel],UV2,W,M_); t.N=Bn[t.src]; e_=lis(1.525,1.465,t.P[:,1])[:,None]; t.P-=t.N*.016*e_; t.P[:,1]-=.012*e_[:,0]
# yeux
def yeux():
    a=proxy('eyes_low-poly',Hm); w=poidsProxy(a); A=RM(a['V'],w); ds=[(RM if n else RF)(proxy('eyes_low-poly',P)['V'],w)-A for P,n in((Hf,0),)]
    for r in(dict(r='african'),dict(r='asian'),dict(r='caucasian',a='old')): P=cr(r['r'],r.get('a','young')); ds.append(reposer(P,'m')(proxy('eyes_low-poly',P)['V'],w)-A-deplace(P))
    ds+= [np.zeros_like(A)]*2; p=piece(A,a['F'],a['T'],a['uv'],w,ds); return p

N=512
srgb=lambda a:np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
y=yeux(); PU=np.array([[.2832,.2841],[.7005,.6967]]); q=np.argmin(np.linalg.norm(y.uv[:,None]-PU[None],axis=2),1); y.uv=y.uv-PU[q]; y.uv=y.uv; r=np.linalg.norm(y.uv,axis=1); y.o=1
y=filtre(y,(r[y.F].max(1)<.30)); 
ui=t.uv[t.P[:,1]>1.60]; a,b=UVB[TB[ile]].reshape(-1,2).min(0),UVB[TB[ile]].reshape(-1,2).max(0); e=.006; t.fen=(a,b,np.zeros(2),np.ones(2)); t.uv=e+(np.clip(t.uv,a,b)-a)/(b-a)*(1-2*e)
EC,EH=np.array([.056,.503]),.049
y.uv=EC+np.clip(y.uv/.24,-1,1)*EH*.97
# peau : couches
def visage(peau,oeil,sourcil,fs,ombre):
    im=srgb(image(peau,t.fen,N,e)); 
    X=np.zeros((N,N,4)); U,V=np.meshgrid((np.arange(N)+.5)/N,1-(np.arange(N)+.5)/N)
    POS=visage.pos; P_=POS[...,:3]; m=visage.m; joue=m&(P_[...,1]>1.70)&(P_[...,1]<1.73)&(P_[...,2]>.09); moy=np.median(im[joue],0); rel=im/moy; rel=1+(rel-1)*(.6 if 'african' in peau else .55 if 'old' in peau else .75)
    # cils et bord des paupières
    lid=visage.lid; rel*= (1-ombre*lid)[...,None]
    X[...,:3]=np.sqrt(np.clip(rel*.5,0,1)); o=np.asarray(Image.open(TEX+oeil).convert('RGBA').convert('RGB')).astype(float)/255; h=o.shape[0]
    k=(abs(U-EC[0])<EH)&(abs(V-EC[1])<EH); du,dv=(U[k]-EC[0])/EH*.24,(V[k]-EC[1])/EH*.24; ex=np.clip(((PU[0,0]+du)*h).astype(int),0,h-1); ey=np.clip(((1-PU[0,1]-dv)*h).astype(int),0,h-1); X[k,:3]=np.sqrt(srgb(np.asarray(Image.fromarray((o*255).astype('u1')).filter(ImageFilter.GaussianBlur(h/200))).astype(float)/255)[ey,ex]*np.array([.92,.92,.95]))
    # poils : sourcils (cartes projetées), cuir chevelu, barbe
    g=proxy('eyebrows_'+sourcil,Hm); ub=(uvde[g['ref']]*g['w'][...,None]).sum(1)/g['w'].sum(1,keepdims=True); p=piece(ub@np.array([[1,0,0],[0,1,0]]),g['F'],g['T'],g['uv'],poidsProxy(g),[]); car=p.uv.copy(); p.uv=e+(p.P[:,:2]-a)/(b-a)*(1-2*e); I,M=trame(p,car,N,0); A=np.asarray(Image.open(TEX+'eyebrows_'+sourcil+'.png').convert('RGBA').split()[3].filter(ImageFilter.GaussianBlur(1.5))).astype(float)/255; h=A.shape[0]; w_=A.shape[1]
    s=np.zeros((N,N)); s[M]=A[np.clip(((1-I[M][:,1])*h).astype(int),0,h-1),np.clip((I[M][:,0]*w_).astype(int),0,w_-1)]; s=np.asarray(Image.fromarray((s*255).astype('u1')).filter(ImageFilter.GaussianBlur(.6))).astype(float)/255*fs
    x_,y_,z_=abs(P_[...,0]),P_[...,1],P_[...,2]; bz=visage.bz
    front=1.748-.012*lis(.0,.045,x_)-.02*lis(.05,.075,x_)+.006*(bz-.5); sc=lis(front-.004,front+.010,y_+0*z_); cote=lis(.045,.020,z_)*lis(1.655,1.675,y_+.35*np.maximum(0,.0-z_)*0+ (z_<-.01)*.05); der=lis(.0,-.02,z_)*lis(1.60,1.625,y_); sc=np.maximum(np.maximum(sc,cote*(z_>-.012)),der)
    sc*=1-lis(.004,.0,abs(x_-.084)+ (y_<1.655)*1+(y_>1.70)*1)*0
    ba=np.maximum(lis(1.615,1.600,y_+x_*-.1),lis(.028,.042,x_)*lis(1.655,1.625,y_))*lis(1.545,1.565,y_)*lis(.03,.055,z_-.0*y_); mou=lis(.0075,.004,abs(y_-1.6335))*lis(.034,.024,x_)*lis(.09,.10,z_); ba=np.maximum(ba,mou)*(1-visage.lev)
    X[...,3]=np.where(m,np.clip(np.maximum(s,np.maximum(sc,ba)*(.55+.6*(bz-.3))),0,1),0); return X
vis=Piece(); vis.uv,vis.F=t.uv,t.F[ile[np.where(sel)[0]]]; I,M=trame(vis,t.P,N,3); visage.pos,visage.m=I,M
visage.bz=np.random.default_rng(1).random((N,N)); visage.bz=np.asarray(Image.fromarray((visage.bz*255).astype('u1')).filter(ImageFilter.GaussianBlur(.8))).astype(float); visage.bz=(visage.bz-visage.bz.min())/np.ptp(visage.bz)
g=proxy('eyelashes_eyelashes01',Hm); ref=np.unique(g['ref']); ref=ref[(abs(Bm[ref,1]-1.6835)<.012)]; uu=e+(uvde[ref]-a)/(b-a)*(1-2*e); L=np.zeros((N,N)); xx,yy=np.meshgrid(np.arange(N)+.5,np.arange(N)+.5)
for (p_,q_),r_ in zip(uu,ref):
    if p_<.05: continue
    d=((xx-p_*N)**2+(yy-(1-q_)*N)**2); L=np.maximum(L,np.exp(-d/5.)*(1 if Bm[r_,1]>1.6835 else .45))
visage.lid=L
# lèvres : rouge marqué de la photo
im=srgb(image('skin_young_caucasian_male_bare.jpg',t.fen,N,e)); ro=im[...,0]/np.maximum(im[...,1],.01); visage.lev=lis(2.3,3.2,ro)*(abs(I[...,1]-1.616)<.02)
SK=[('young_caucasian_male','eyes_grey.png','eyebrow001',.95,.55),('young_caucasian_female','eyes_grey.png','eyebrow002',.9,.85),('young_african_male','eyes_grey.png','eyebrow001',.95,.55),('young_african_female','eyes_grey.png','eyebrow002',.9,.85),('young_asian_male','eyes_grey.png','eyebrow001',.95,.55),('young_asian_female','eyes_grey.png','eyebrow002',.9,.85),('old_caucasian_male','eyes_grey.png','eyebrow006',.9,.5),('old_caucasian_female','eyes_grey.png','eyebrow002',.8,.7)]
if __name__=='__main__':
    V_=[visage('skin_'+s+'_bare.jpg',o,q,f,om) for s,o,q,f,om in SK]; np.save('visages.npy',np.array(V_).astype('f4'))
    Sx=Image.new('RGB',(N*4,N*2)); 
    for i,v in enumerate(V_): Sx.paste(Image.fromarray((np.clip(v[...,:3]*(1-.8*v[...,3:]),0,1)*255).astype('u1')),((i%4)*N,i//4*N))
    Sx.resize((1600,800)).save('vis.png')
