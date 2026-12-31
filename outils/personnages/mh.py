import gzip,json,struct,numpy as np
R='/tmp/mh/ara3d-data/package/assets/'
def pack(f):
    b=open(R+f,'rb').read()
    if b[:2]==b'\x1f\x8b': b=gzip.decompress(b)
    n=struct.unpack('<I',b[4:8])[0]; h=json.loads(b[8:8+n].decode()); o=8+n; o+=(-o)%8 if False else 0
    T=dict(Uint32Array='<u4',Float32Array='<f4',Uint8Array='u1',Uint16Array='<u2',Int16Array='<i2')
    A={}
    for a in h['arrays']: A[a['name']]=np.frombuffer(b,T[a['type']],a['length'],o+a['offset'])
    return h['meta'],A
BM,BA=pack('base.pack'); TM,TA=pack('targets.pack'); P0=BA['positions'].reshape(-1,3).astype(float)
def cible(n):
    s,c,k=TM['targets'][n]; i=np.cumsum(TA['idx'][s:s+c].astype(np.int64)); f=lambda a:np.cumsum((TA[a+'lo'][s:s+c].astype(np.uint16)|(TA[a+'hi'][s:s+c].astype(np.uint16)<<8)).astype(np.int16),dtype=np.int16)*k
    return i,np.stack([f('x'),f('y'),f('z')],1)
def corps(d):
    P=P0.copy()
    for n,w in d.items():
        i,v=cible(n); P[i]+=v*w
    return P
def tris(A):
    s=A['faceSizes'] if 'faceSizes' in A else np.full(len(A['faceVerts'])//4,4,'u1'); fv,ft=A['faceVerts'],A['faceUVs']; V=[];T=[];o=0
    st=np.concatenate([[0],np.cumsum(s)[:-1]]).astype(int); q=st[s==4]; t=st[s==3]
    ix=np.concatenate([np.stack([q,q+1,q+2],1),np.stack([q,q+2,q+3],1),np.stack([t,t+1,t+2],1)]); return fv[ix].astype(int),ft[ix].astype(int)
def proxy(f,P):
    m,A=pack('proxies/'+f+'.pack'); r=A['refs'].reshape(-1,3).astype(int); w=A['weights'].reshape(-1,3); o=A['offsets'].reshape(-1,3); s=np.array([1. if e is None else abs(P[e[0],k]-P[e[1],k])/e[2] for k,e in enumerate(m["scale"] or [None]*3)])
    V=(P[r]*w[...,None]).sum(1)+o*s; F,T=tris(A); return dict(m=m,V=V,F=F,T=T,uv=A['uvs'].reshape(-1,2),ref=r,w=w,sup=A['deleteVerts'])
def homme(**k): return corps({'macrodetails/caucasian-male-young':1,'macrodetails/universal-male-young-averagemuscle-averageweight':1,**k})
def femme(**k): return corps({'macrodetails/caucasian-female-young':1,'macrodetails/universal-female-young-averagemuscle-averageweight':1,**k})
def normales(V,F):
    a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]; n=np.cross(b-a,c-a); N=np.zeros_like(V)
    for k in range(3): np.add.at(N,F[:,k],n)
    return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)
def ecrire(f,V,F,T,uv):   # sommets dedoubles
    p=np.concatenate([V[F.ravel()],normales(V,F)[F.ravel()]],1).astype('<f4'); u=uv[T.ravel()].astype('<f4'); open(f,'wb').write(np.concatenate([p,u],1).astype('<f4').tobytes())
