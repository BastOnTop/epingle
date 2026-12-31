import pickle,json,numpy as np
from PIL import Image
P_=pickle.load(open('pieces.pkl','rb')); C=np.load('couches.npy'); V=np.load('visages.npy'); import copy; O=json.load(open('chapeaux.json')); N=512
from PIL import ImageDraw
from scipy.ndimage import binary_erosion
from cuire import etaler
im=Image.new('L',(N,N)); d_=ImageDraw.Draw(im); t_=P_['tete']      # coutures du cou : on rogne le bord de la peau puis on l'étale, pour qu'aucun liseré n'apparaisse
for f_ in t_['F']: d_.polygon([(u_*N,(1-v_)*N) for u_,v_ in t_['uv'][f_]],fill=255)
mk=np.asarray(im)>0; oe=np.zeros((N,N),bool); oe[int(.44*N):int(.56*N),:int(.11*N)]=1; mk=binary_erosion(mk,iterations=5)|(mk&oe)
for i_ in range(len(V)):
    A_=np.where(mk[...,None],V[i_],0); m_=mk.copy()
    for _ in range(14): A_,m_=etaler(A_,m_)
    V[i_]=np.where(m_[...,None],A_,.70)*np.array([1,1,1,1]); V[i_][~m_,3]=0
LG=len(C); g=np.random.default_rng(2).random((N,N)); yy,xx=np.mgrid[0:N,0:N]; tissu=np.zeros((N,N,4)); tissu[...,0]=.80+.05*(g-.5); tissu[...,1:3]=.5; 
K=44; ph=xx/N*2*np.pi*K; mai=np.sin(yy/N*2*np.pi*40)*(np.cos(ph)>0); tri=np.zeros((N,N,4)); tri[...,0]=.70+.13*np.cos(ph)+.03*mai+.04*(g-.5); tri[...,1]=.5-.20*np.sin(ph)*-1; tri[...,2]=.5+.06*mai      # tricot du bonnet
C=np.concatenate([C,tissu[None],tri[None]])
mat={'casquette':'coiffe','bonnet':'coiffe','paille':'coiffe','casque':'coiffe','lunettes':'verres','sacdos':'sac'}
for n,o in O.items():
    p=np.array(o['P']).reshape(-1,3); q=np.array(o['N']).reshape(-1,3); F=np.array(o['F']).reshape(-1,3); W=np.zeros((len(p),15)); W[:,1 if n=='sacdos' else 2]=1
    if n=='sacdos':      # sangles et sac posés par-dessus la veste
        from scipy.ndimage import gaussian_filter1d as gf
        VV=[P_[k]['P'] for k in('veste','pull')]; th=np.linspace(-2.6,2.62,46); P2,F2=[p],[F]; base=len(p)      # sangles : un ruban souple qui passe sur l'épaule et rejoint le bas du sac
        def rayon(x0,t):
            k=[0]
            for V_ in VV:
                q_=V_[(abs(V_[:,0]-x0)<.013)&(V_[:,1]>.98)]; y_,z_=q_[:,1]-1.30,q_[:,2]; an=np.arctan2(z_,y_); m_=abs(np.angle(np.exp(1j*(an-t))))<.13; k.append((np.hypot(y_,z_)[m_].max()+.001) if m_.any() else 0)
            return max(k)
        cx=np.array([.092+.042*max(0,min(1,(t-1.2)/1.4))**1.3+.02*max(0,min(1,(-t-1.2)/1.4)) for t in th]); RR=[]
        for dx in(-.017,.017):
            r_=np.array([rayon(c+dx,t) for c,t in zip(cx,th)]); ok=r_>0; RR.append(gf(np.interp(th,th[ok],r_[ok]),1.4))
        for sg in(1,-1):
            vv=[]
            for i_,t in enumerate(th):
                n_=np.array([0,np.cos(t),np.sin(t)])
                for dx,r_,e_ in((-.017,RR[0],.002),(-.017,RR[0],.0125),(.017,RR[1],.0125),(.017,RR[1],.000)): vv.append(np.array([sg*(cx[i_]+dx),1.30,0])+n_*(r_[i_]+e_))
            vv=np.array(vv); ff=[]
            for i_ in range(len(th)-1):
                for a_ in range(4):
                    b_=(a_+1)%4; A_,B_,C_,D2=base+i_*4+a_,base+i_*4+b_,base+(i_+1)*4+b_,base+(i_+1)*4+a_; ff+=[[A_,B_,C_],[A_,C_,D2]]
            ff=np.array(ff); c_=vv.reshape(-1,4,3).mean(1); t0=ff[4*20*2//2]-base; t0=ff[8*22+2]-base; n0=np.cross(vv[t0[1]]-vv[t0[0]],vv[t0[2]]-vv[t0[0]])
            if n0@(vv[t0].mean(0)-c_[22])<0: ff=ff[:,::-1]
            P2.append(vv); F2.append(ff); base+=len(vv)
        from mh import normales
        q=np.concatenate([q]+[normales(v_,f_-f_.min()) for v_,f_ in zip(P2[1:],F2[1:])]); p=np.concatenate(P2); F=np.concatenate(F2); W=np.zeros((len(p),15)); W[:,1]=1
    elif n=='lunettes':      # monture fine, verres galbés, branches jusqu'aux oreilles
        zl=lambda x:.1230-5.0*x*x; P2=[]; F2=[]; nb=0; se=lambda t,e=.72:(np.sign(np.cos(t))*abs(np.cos(t))**e,np.sign(np.sin(t))*abs(np.sin(t))**e)
        def met(v,f):
            global nb
            v=np.array(v,float); f=np.array(f); c=v.mean(0); fn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); P2.append(v); F2.append(f+nb); nb+=len(v)
        def tube(pts,r,ferme=False):
            pts=np.array(pts); K=len(pts); v=[]; f=[]
            for i_ in range(K):
                d=pts[(i_+1)%K]-pts[i_-1] if ferme else pts[min(i_+1,K-1)]-pts[max(i_-1,0)]; d/=np.linalg.norm(d); u_=np.cross(d,[.05,.1,1] if abs(d[2])<.8 else [0,1,0]); u_/=np.linalg.norm(u_); w_=np.cross(d,u_)
                for a_ in range(4): v.append(pts[i_]+r*(u_*np.cos(a_*np.pi/2+.785)+w_*np.sin(a_*np.pi/2+.785)))
            for i_ in range(K if ferme else K-1):
                j_=(i_+1)%K
                for a_ in range(4): b_=(a_+1)%4; f+=[[i_*4+a_,i_*4+b_,j_*4+b_],[i_*4+a_,j_*4+b_,j_*4+a_]]
            met(v,f)
        for sg in(1,-1):
            T_=[2*np.pi*i_/18 for i_ in range(18)]; bord=[(sg*(.0335+.0245*se(t)[0]),1.6795+.0195*se(t)[1]-.002*abs(se(t)[0])) for t in T_]; bord=[(x,y,zl(x)) for x,y in bord]
            tube(bord,.0021,True); f_=[[18,i_,(i_+1)%18] for i_ in range(18)]; f_=f_ if sg>0 else [q_[::-1] for q_ in f_]; met(bord+[(sg*.0335,1.6795,zl(.0335)+.003)],f_)
            tube([(sg*.0575,1.687,.1065),(sg*.0665,1.688,.100),(sg*.0785,1.688,.055),(sg*.0835,1.686,.010),(sg*.0830,1.674,-.006)],.0024)
        tube([(-.0095,1.685,.1225),(0,1.6875,.1245),(.0095,1.685,.1225)],.0021)
        from mh import normales
        p=np.concatenate(P2); F=np.concatenate(F2); q=normales(p,F); W=np.zeros((len(p),15)); W[:,2]=1
    else: p[:,2]=(p[:,2]+.014)*1.065+.012; p[:,1]+=.013; p[:,0]*=1.02
    if n=='bonnet':      # bonnet : révolution avec revers
        pr=[(.955,1.690),(.99,1.685),(1.035,1.690),(1.045,1.712),(1.035,1.733),(1.005,1.738),(.985,1.735),(.985,1.750),(.955,1.777),(.87,1.802),(.70,1.822),(.42,1.834),(.02,1.838)]; na=30
        th=np.linspace(-np.pi,np.pi,na+1); p=np.array([[k*.091*np.sin(t),y+k*.1175*np.cos(t)*.14*(1 if y<1.76 else .6),.0035+k*.1175*np.cos(t)] for k,y in pr for t in th]); L=np.concatenate([[0],np.cumsum(np.hypot(np.diff([k*.105 for k,_ in pr]),np.diff([y for _,y in pr])))])
        uv_=np.array([[(t/np.pi*.5+.5),.03+.94*l/L[-1]] for l in L for t in th]); F=np.array([[a,a+1,a+na+2] if h==0 else [a,a+na+2,a+na+1] for r_ in range(len(pr)-1) for c_ in range(na) for a in [r_*(na+1)+c_] for h in(0,1)])
        q=np.zeros_like(p); fn=np.cross(p[F[:,1]]-p[F[:,0]],p[F[:,2]]-p[F[:,0]]); [np.add.at(q,F[:,k],fn) for k in range(3)]; q=q.reshape(len(pr),na+1,3); q[:,0]+=q[:,-1]; q[:,-1]=q[:,0]; q=q.reshape(-1,3); q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-9
        if (q[na*3]*(p[na*3]-[0,1.72,0])).sum()<0: q=-q; F=F[:,::-1]
        W=np.zeros((len(p),15)); W[:,2]=1
    a=np.arctan2(p[:,0],p[:,2]-.012); uv=np.stack([.5+p[:,0]*1.6+np.sign(p[:,2])*.0,.5+(p[:,1]-1.70+p[:,2]*.5)*1.6],1).clip(.02,.98); M=[np.zeros_like(p)]
    if n=='bonnet': uv=uv_
    if n=='sacdos':      # les sangles suivent la forme du vêtement
        from scipy.spatial import cKDTree
        V_=P_['pull']; d_,j_=cKDTree(V_['P']).query(p); M[0]=np.where((np.arange(len(p))>=len(O[n]['P'])//3)[:,None],V_['M'][0][j_],0); L_=len(th)*4; b_=len(O[n]['P'])//3
        for g_ in(0,1): z_=M[0][b_+g_*L_:b_+(g_+1)*L_].reshape(-1,4,3); z_[:]=gf(z_.mean(1,keepdims=True).repeat(4,1),2.5,axis=0)
    if n not in('sacdos',): M[0]=np.tile([0,-.006,-.010],(len(p),1)).astype(float)
    P_[n]=dict(P=p,N=q,uv=uv,W=W,F=F,M=M,c=LG+(n=='bonnet'),mat=mat[n])
q=P_['chaussures']['P']; k=q[:,1]<.088; q[k,1]=(q[k,1]+.017)*.088/.105
R={}
def plat(n,p):   # très loin : une teinte unie par sommet, prise au milieu du dessin
    A=C[p['c']]; ix=lambda u:(np.clip(((1-u[:,1])*N).astype(int),0,N-1),np.clip((u[:,0]*N).astype(int),0,N-1)); a=A[ix(p['uv'])]; cl=(a[:,3]>.5).astype(int) if p['mat']!='poil' else np.zeros(len(a),int); o=p['uv'].copy()
    for c in(0,1):
        k=np.where(cl==c)[0]
        if len(k)==0: continue
        cand=k if p['mat']!='poil' else np.where(a[:,3]>.95)[0]; v=cand[np.argmin(abs(a[cand,0]-np.median(a[cand,0]))+abs(a[cand,1]-.5)+abs(a[cand,2]-.5))]; o[k]=p['uv'][v]
    return o
for n,p in P_.items():
    W=p['W']; o=np.argsort(-W,1)[:,:3]; w=np.take_along_axis(W,o,1); w[w<.02]=0; w/=w.sum(1,keepdims=True); 
    v=np.concatenate([p['P'],p['N'],p['uv'],o,w]+p['M'],1); R[n]=dict(plat=None if n=='tete' else plat(n,p).round(5).ravel().tolist(),mat=p['mat'],c=p['c'],nm=len(p['M']),pas=v.shape[1],v=v.round(5).ravel().tolist(),i=p['F'].ravel().tolist())
json.dump(R,open('brut.json','w'))
np.save('couches_f.npy',C)
# images
g=lambda a:(np.clip(a,0,1)*255+.5).astype('u1'); S=Image.new('RGB',(2048,2048))
for i,v in enumerate(V): S.paste(Image.fromarray(g(v[...,:3])),(i%4*N,i//4*N)); S.paste(Image.fromarray(np.repeat(g(v[...,3:]),3,2)),(i%4*N,(2+i//4)*N))
S.save('visages.webp',quality=86,method=6)
T=[(l,c) for l in range(len(C)) for c in range(4) if not(np.ptp(C[l,...,c])<.02 or (P_ and l>=LG-5 and l<LG and c in(1,2)))]; co=8; S=Image.new('L',(co*N,-(-len(T)//co)*N)); 
for i,(l,c) in enumerate(T): S.paste(Image.fromarray(g(C[l,...,c])),(i%co*N,i//co*N))
S.convert('RGB').save('tissus.webp',quality=80,method=6); json.dump(dict(plans=T,n=len(C)),open('plans.json','w')); print(S.size,len(T),len(C))
