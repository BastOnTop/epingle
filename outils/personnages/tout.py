from pieces import *
import pickle
NC=512; COU=[]
def couche(R,NX=None,NY=None,A=None,n=NC):
    X=np.zeros((n,n,4)); X[...,0]=R; X[...,1]=.5 if NX is None else NX; X[...,2]=.5 if NY is None else NY; X[...,3]=0 if A is None else A; COU.append(X); return len(COU)-1
def plein(im,zone,n=NC):   # place une image de zone dans une couche vide
    return im
def plisser(p,f,force,n=NC):
    """Relief de tissu : hauteur f(position), en mètres, convertie en normale dans l'espace uv."""
    I,M=trame(p,p.P,n,4); h=f(I[...,0],I[...,1],I[...,2]); du=np.gradient(I,axis=1); dv=-np.gradient(I,axis=0); hx=np.gradient(h,axis=1); hy=-np.gradient(h,axis=0); lu=np.maximum(np.linalg.norm(du,axis=2),2e-4); lv=np.maximum(np.linalg.norm(dv,axis=2),2e-4); sx_,sy_=np.clip(hx/lu*force,-1,1)*M,np.clip(hy/lv*force,-1,1)*M; e=~ndi.binary_erosion(M,iterations=3); sx_[e]*=.0; sy_[e]*=.0
    return sx_,sy_,h,M,I
import scipy.ndimage as ndi
def compose(nm,sx_,sy_,sat=1.6):
    nx,ny=(nm[...,0]*2-1)*sat-sx_,(nm[...,1]*2-1)*sat-sy_; l=np.sqrt(1+0*nx); q=np.maximum(1,np.hypot(nx,ny)/.92); return .5+.5*nx/q,.5+.5*ny/q
def ridge(x,y,z,f,g=0):
    q=np.stack([x*f[0],y*f[1],z*f[2]],-1); return (1-abs(2*bruit(q,g)-1))**2
T_=lambda x,y:(abs(x)-EP[0])*.375+(y-EP[1])*-.927
def h_manche(x,y,z):   # plis : manche (coude, poignet), taille, aisselle
    a=abs(x); s=T_(x,y); bras=lis(.12,.17,a-(1.45-y)*.12)*lis(-.03,.06,s); tor=1-bras
    b=ridge(a+z*.8,s+z*.55,z,(7,24,7))*.0052*np.exp(-((s-.285)/.09)**2)+ridge(a,s-z*.5,z,(6,17,6),3)*.0034+ridge(a,s,z,(5,34,5),5)*.0040*lis(.42,.50,s)
    c=ridge(x,y+.22*x+.10*a+.015*np.sin(x*17+y*9),z,(4,12,4),7)*.0046*lis(1.30,1.12,y)+ridge(x*.6,y*1.0-a*1.0+.35*x+.02*np.sin(x*23),z,(6,9,6),2)*.0024*lis(1.10,1.30,y)*lis(.05,.12,a)+ridge(x,y,z,(9,4,9),9)*.0022
    return b*bras+c*tor
P_={}
def ajoute(nom,p,c,mat): P_[nom]=dict(P=p.P,N=p.N,uv=p.uv,W=p.W,F=p.F,M=p.M,c=c,mat=mat)
def rentrer(p,k): p.P=p.P-p.N*np.asarray(k)[:,None]; return p
def garde(p):   # os 3 plus lourds au moment de l'export
    return p
# tête + yeux
y.M=[np.concatenate([m]) for m in y.M]; n=len(t.P); tt=Piece(); 
for a_ in('P','N','uv','W'): setattr(tt,a_,np.concatenate([getattr(t,a_),getattr(y,a_)]))
tt.M=[np.concatenate([u_,v_]) for u_,v_ in zip(t.M,y.M)]; tt.F=np.concatenate([t.F,y.F+n]); ajoute('tete',tt,-1,'visage')
solid=lambda nom,fen:image(nom,fen,NC,mode='L')
def detail(im,mask=None):   # ombre et usure, moyenne ramenée à .8
    m=np.median(im); return np.clip(.80+(im-m)*1.0,0,1)
def nm(f,fen): 
    q=image(f,fen,NC); return q
# t-shirt
p=cadre(vetement('outfit_male_casualsuit06',[0])); im=solid('outfit_male_casualsuit06_dye.jpg',p.fen); I,M=trame(p,p.P,NC,3); logo=(I[...,2]>.03)&(I[...,1]>1.2)&(I[...,1]<1.42); im[logo]=np.maximum(im[logo],np.median(im)); sx_,sy_,h,M,_=plisser(p,h_manche,.55); a,b=compose(nm('outfit_male_casualsuit06_normal.jpg',p.fen),sx_,sy_); ts=p; ajoute('tshirt',p,couche(detail(im)-.10*(1-np.clip(h/.005,0,1))*M,a,b),'haut')
q=vetement('outfit_male_casualsuit06',[0]); cadre(q); a_=abs(q.P[:,0]); f=np.maximum(a_-.131-lis(1.40,1.26,q.P[:,1])*.10,-(np.sqrt(q.P[:,0]**2+((q.P[:,1]-1.575)*.8)**2+(q.P[:,2]-.02)**2)-.112)); q=couper(q,f); ajoute('debardeur',q,0,'haut')
# pull
p=cadre(vetement('outfit_male_casualsuit02',[1])); im=solid('outfit_male_casualsuit02_solid.jpg',p.fen); I,M=trame(p,p.P,NC,3); im[:]=np.median(im)
cote=np.zeros((NC,NC)); s=T_(I[...,0],I[...,1]); an=np.arctan2(I[...,0],I[...,2]); bas_=lis(.955,.945,I[...,1])*(abs(I[...,0])<.22); poi=lis(.475,.485,s)*(abs(I[...,0])>.25); col=lis(.098,.090,np.sqrt(I[...,0]**2+(I[...,1]-1.53)**2+(I[...,2]-.0)**2))
sx_,sy_,h,M,_=plisser(p,lambda x,y_,z:h_manche(x,y_,z)*1.15*(1-.7*np.maximum(bas_,poi))+np.sin(an*110)*.0008*bas_+np.sin(np.arctan2(z,abs(x)-.36)*36)*.0008*poi+.003*np.maximum(bas_,poi),1.5); ajoute('pull',p,couche(.82-.10*(1-np.clip(h/.006,0,1))*M-.14*np.maximum(np.maximum(bas_*(np.sin(an*110)<0),poi*(np.sin(np.arctan2(I[...,2],abs(I[...,0])-.36)*36)<0)),0)-.10*col,.5-.5*np.clip(sx_,-.9,.9),.5-.5*np.clip(sy_,-.9,.9)),'haut')
# veste ouverte sur un t-shirt
v5=vetement('outfit_male_casualsuit05',[0,1,2]); p=cadre(v5); im=solid('outfit_male_casualsuit05_dye.jpg',p.fen); inter=np.isin(p.lab,[2]).astype(float); rentrer(p,.007*inter*lis(1.47,1.40,p.P[:,1])+.002*inter); m_i,_=trame(p,inter[:,None],NC,3); m_i=(m_i[...,0]>.5)*1.; col=np.isin(p.lab,[0]).astype(float); sx_,sy_,h,M,_=plisser(p,h_manche,.30); a,b=compose(nm('outfit_male_casualsuit05_normal.jpg',p.fen),sx_,sy_); im2=im.copy(); med=np.median(im[(m_i<.5)&M&(im>.3)]); R_=np.where(m_i>.5,.88,np.clip(.80+(im2-med)*1.1,.2,1)); ajoute('veste',p,couche(R_,a,b,m_i),'haut')
# manteau long, tiré du veston
p=vetement('outfit_male_elegantsuit01',[1]); y0=.97; bas=p.P[:,1].min(); k=p.P[:,1]<y0; d=(y0-p.P[:,1])/(y0-bas); 
ch=k&(np.linalg.norm(p.P[:,[0,2]],axis=1)<.30)&(abs(p.P[:,0])<.235)&(p.W[:,[4,5,7,8]].sum(1)<.2); ev=np.where(ch,np.clip(d,0,1),0); p.P[:,1]=np.where(ch,y0-ev*(y0-.60),p.P[:,1]); p.P[:,0]*=1+.10*ev; p.P[:,2]=p.P[:,2]*(1+.16*ev); 
dr=lis(-.05,.05,p.P[:,0]); w=np.zeros_like(p.W); w[:,9]=dr*.62;w[:,12]=(1-dr)*.62;w[:,0]=.38; g_=(lis(.90,.70,p.P[:,1])*ch)[:,None]; p.W=p.W*(1-g_)+w*g_; p.M[0]=np.where(ch[:,None],p.M[0]*(1-.5*ev[:,None]),p.M[0])
rentrer(p,-.016*lis(1.02,.92,p.P[:,1])*ch); cadre(p); im=solid('outfit_male_elegantsuit01_dye.jpg',p.fen); f0=Image.open(TEX+'outfit_male_elegantsuit01.jpg').convert('L'); br=image('outfit_male_elegantsuit01.jpg',p.fen,NC,mode='L'); I,M=trame(p,p.P,NC,3); m_i=((br>.45)&(I[...,1]>1.15)&(I[...,2]>.0)&(abs(I[...,0])<.12)|(br>.5)&(T_(I[...,0],I[...,1])>.47)); m_i=ndi.binary_closing(m_i,iterations=9)*1.; sx_,sy_,h,M,_=plisser(p,lambda x,y_,z:h_manche(x,y_,z)*.8+ridge(x,y_,z,(9,2.2,9),4)*.006*lis(.98,.75,y_),1.2); ajoute('manteau',p,couche(np.clip(.80+(im-np.median(im[M]))*1.1,.2,1),.5-.5*np.clip(sx_,-.9,.9),.5-.5*np.clip(sy_,-.9,.9),m_i),'haut')
# pantalon, short, jupe
p=cadre(vetement('outfit_male_casualsuit06',[1])); rentrer(p,.022*lis(.885,.945,p.P[:,1])); im=solid('outfit_male_casualsuit06_dye.jpg',p.fen); q=nm('outfit_male_casualsuit06_normal.jpg',p.fen); I,M=trame(p,p.P,NC,3)
hp=lambda x,y_,z:ridge(x,y_+z*.4,z,(8,22,8),3)*.0050*np.exp(-((y_-.13)/.09)**2)+ridge(x,y_-z*.5,z,(7,20,7),6)*.0035*np.exp(-((y_-.50)/.09)**2)
sx_,sy_,h,M,_=plisser(p,hp,.55); a,b=compose(q,sx_,sy_,1.8); ajoute('pantalon',p,couche(np.clip(.78+(im-np.median(im[M]))*.40,.3,1),a,b),'bas'); LP=len(COU)-1
q=couper(cadre(vetement('outfit_male_casualsuit06',[1])),0*0+(.565-vetement('outfit_male_casualsuit06',[1]).P[:,1])); g_=lis(.86,.62,q.P[:,1]); rentrer(q,.022*lis(.885,.945,q.P[:,1])); q.P+=q.N*[1,0,1]*(.016*g_)[:,None]; ajoute('short',q,LP,'bas')
p=cadre(vetement('outfit_female_elegantsuit01',[0])); p.P[:,1]=.965-(p.P[:,1].max()-p.P[:,1])*(.965-.56)/(np.ptp(p.P[:,1])); rentrer(p,.016*lis(.89,.94,p.P[:,1])); f_=lis(.90,.56,p.P[:,1]); p.P[:,0]*=1+.20*f_; p.P[:,2]*=1+.18*f_; dr=lis(-.09,.09,p.P[:,0]); w=np.zeros_like(p.W); g_=lis(.93,.70,p.P[:,1])*.62; w[:,9]=dr*g_;w[:,12]=(1-dr)*g_;w[:,0]=1-g_; p.W=w; sx_,sy_,h,M,_=plisser(p,lambda x,y_,z:ridge(np.arctan2(x,z)*.12,y_,z*0,(60,2.5,1),4)*.010*lis(.93,.60,y_),.6); ajoute('jupe',p,couche(.82-.12*(1-np.clip(h/.008,0,1))*M,.5-.5*np.clip(sx_,-.9,.9),.5-.5*np.clip(sy_,-.9,.9)),'bas')
# chaussures (chaussettes : masque)
p=cadre(vetement('shoes_shoes05')); br=image('outfit_shoes05.jpg',p.fen,NC); im=br.mean(2); I,M=trame(p,p.P,NC,3); m_i=(I[...,1]>.080)*1.; im=np.where(m_i>.5,np.median(im[M&(m_i<.5)]),im); ajoute('chaussures',p,couche(np.clip(.85+(im-np.median(im[M]))*1.0,.15,1),A=m_i),'cuir'); print('chaussures y',p.P[:,1].min().round(3),p.P[:,1].max().round(3))
# peau nue : bras, mains, torse, jambes
im=np.asarray(Image.open(TEX+'skin_young_caucasian_male_bare.jpg').convert('L').resize((NC,NC),Image.LANCZOS)).astype(float)/255; im=srgb(im); LC=couche(np.clip(np.sqrt(np.clip(im/np.median(im)*.5,0,1)),0,1))

kk=(FB<13380).all(1)
def nu(cond,nom):
    s_=cond(Bm[FB].mean(1),W[FB].mean(1))&kk; q=piece(Bm,FB[s_],TB[s_],UVB,W,[Bf-Bm]); q.N=Bn[q.src]; ajoute(nom,q,LC,'peau')
t_=lambda P:(abs(P[:,0])-EP[0])*.375*1+(P[:,1]-EP[1])*-.927
nu(lambda P,w:(w[:,[5,8]].sum(1)>.35)|((w[:,[4,5,7,8]].sum(1)>.5)&(t_(P)>.485)),'mains')
nu(lambda P,w:(w[:,[3,4,5,6,7,8]].sum(1)>.55)&(w[:,[5,8]].sum(1)<=.6)&(t_(P)<.56)&(t_(P)>.075),'bras')
nu(lambda P,w:(P[:,1]>.86)&(P[:,1]<1.56)&(w[:,[4,5,7,8]].sum(1)<.4)&(w[:,2]<.9)&(t_(P)*(w[:,[3,6]].sum(1)>.6)<.16),'torse'); q_=P_['torse']; q_['P']=q_['P']-q_['N']*(.004+.006*lis(1.40,1.30,q_['P'][:,1]))[:,None]
nu(lambda P,w:(P[:,1]<.612)&(P[:,1]>.075)&(w[:,[3,4,5,6,7,8]].sum(1)<.3),'jambes')
# coiffures : une couche chacune, transparence comprise
for nom,f in dict(court='hair_culturalibre_hair_02',long='hair_long01',chignon='hair_rehmanpolanski_hair_bun_brown',queue='hair_ponytail01',boucles='hair_afro01').items():
    p=vetement(f); W0=np.zeros_like(p.W); W0[:,2]=1; p.W=W0; b_=.5*lis(1.50,1.30,p.P[:,1]); p.W[:,1]=b_; p.W[:,2]=1-b_
    p.uv=np.clip(p.uv,0,1); z=np.asarray(Image.open(TEX+f+'_dye.png').convert('RGBA').resize((NC,NC),Image.LANCZOS)).astype(float)/255; al=z[...,3]; l=z[...,:3].mean(2); m=al>.5; I_=np.where(m,l,0)[...,None]; MM=m.copy()
    for _ in range(12): I_,MM=etaler(I_,MM)
    l=I_[...,0]; l=np.clip(.62+(l-l[m].mean())*.85/(l[m].std()*4+.1),.08,1); al=np.clip(al*1.9,0,1) if nom=='boucles' else al; ajoute(nom,p,couche(l,A=al),'poil')
pickle.dump(P_,open('pieces.pkl','wb')); np.save('couches.npy',np.array(COU).astype('f4')); print({k:(len(v['F']),len(v['P'])) for k,v in P_.items()})
q=Image.new('RGB',(256*len(COU),512))
for i,c in enumerate(COU): q.paste(Image.fromarray((c[...,0]*255).astype('u1')).resize((256,256)),(i*256,0)); q.paste(Image.fromarray((np.stack([c[...,1],c[...,2],c[...,3]],-1).clip(0,1)*255).astype('u1')).resize((256,256)),(i*256,256))
q.save('couches.png')
