"""Where the intermediate peak comes from: exact windowed terms of y and of Fx,
and the ranks other splits of the same total budget would need."""
import json, numpy as np
D,R='sweep',12; N=1<<R; e=np.sqrt(2*R-1)
rd=lambda f:np.fromfile(f"{D}/{f}","<c16").reshape(N,N)
sl=lambda b:tuple(slice(v*(N>>q),(v+1)*(N>>q)) for q,v in b)
sites=lambda b:[2*l+a for l in range(R) for a in (0,1) if l>=b[a][0]]
def ds(block,b):
    s=[2*l for l in range(b[0][0],R)]+[2*l+1 for l in range(b[1][0],R)]
    t=block.reshape((2,)*len(s)).transpose(np.argsort(s))
    for i in range(6,len(s)-5):   # middle cuts hold the largest bonds
        q=np.linalg.svd(t.reshape(1<<i,-1),compute_uv=False); yield np.sqrt(np.append(np.cumsum(q[::-1]**2)[::-1],0))
rank=lambda q,tol:int(np.argmax(q<=tol/e))
x,y=rd('x.c128'),rd('y.c128'); fx=np.fft.fft2(x,norm='ortho'); nx=np.linalg.norm(x)
t=json.load(open(f'{D}/inverse0.tree.json')); nodes=t['nodes']
m=np.fromfile(f'{D}/inverse0.terms.f64','<f8').reshape(-1,7)
rem=t['allowance']-t['application_error']; n=len(nodes)
print('norm',nx,'remaining/|x|',rem/nx,'nodes',n)
print('height: node with the largest bond, bond, |F_A|/|x|, |P_A(y-Fx)|/|P_A Fx|, max bond over nodes with |F_A|>1e-2|x|, median node norm')
for h in range(max(q['height'] for q in nodes)+1):
    s=m[m[:,2]==h]; b=s[np.argmax(s[:,4])]; q=nodes[int(b[1])]; c=sl(q['box'])
    big=[i for i,v in enumerate(nodes) if v['height']==h and v['weight']**.5>1e-2*nx]
    w=s[np.isin(s[:,1],big)]
    print(h,int(b[1]),q['box'],int(b[4]),'%.1e'%(q['weight']**.5/nx),'%.1e'%(np.linalg.norm(y[c]-fx[c])/np.linalg.norm(fx[c])),int(w[:,4].max()) if len(w) else None,'%.1e'%np.median([v['weight']**.5/nx for v in nodes if v['height']==h]))
print('peak terms: rank of the exact term from y | from Fx, at the present budget; and with the same total split evenly over nodes')
for h in (3,4,5):
    s=m[m[:,2]==h]
    for b in s[np.argsort(-s[:,4])][:2]:
        j,i=int(b[0]),int(b[1]); q,k=nodes[i],t['k_leaves'][j]; out=[]
        for src in (y,fx):
            w=np.zeros((N,N),complex); w[sl(q['box'])]=src[sl(q['box'])]
            D_=list(ds(np.fft.ifft2(w,norm='ortho')[sl(k)],k))
            even=rem/np.sqrt(n)*.5**((k[0][0]+k[1][0])/2)
            out.append((max(rank(d,b[6]) for d in D_),max(rank(d,even) for d in D_),float(D_[0][0])))
        print(h,'node',i,'leaf',j,'bond',int(b[4]),'allow %.2e even %.2e'%(b[6],even),'y (now, even, norm)',out[0],'Fx',out[1])
