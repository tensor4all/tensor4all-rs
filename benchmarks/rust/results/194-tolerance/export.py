"""Reduce the raw dumps to the small files that are published: spectra.json and heights.csv."""
import json, os, numpy as np
R=12; N=1<<R; D='sweep'
s=json.load(open('spectra12.json')); t=json.load(open(f'{D}/inverse0.tree.json'))
rd=lambda f:np.fromfile(f"{D}/{f}","<c16").reshape(N,N)
sl=lambda b:tuple(slice(v*(N>>q),(v+1)*(N>>q)) for q,v in b)
fx=np.fft.fft2(rd('x.c128'),norm='ortho'); p=s['peak']; w=np.zeros((N,N),complex); c=sl(p['r_box']); w[c]=fx[c]
k=p['k_box']; b=np.fft.ifft2(w,norm='ortho')[sl(k)]
o=[2*l for l in range(k[0][0],R)]+[2*l+1 for l in range(k[1][0],R)]
rows=sum(v<=p['cut'] for v in o)
q=np.linalg.svd(b.reshape((2,)*len(o)).transpose(np.argsort(o)).reshape(1<<rows,-1),compute_uv=False)
p['exact_term_from_Fx']={'sigma':q.tolist()}
cut=lambda e:{a:([float('%.4e'%v) for v in b['sigma'][:320]] if isinstance(b,dict) and 'sigma' in b else b) for a,b in e.items()}
json.dump({'norm_x':s['norm_x'],'root':cut(s['root']),'peak':cut(p),
  'root_leaves':{'columns':['dx','x','dy','y','bond','allowance','D8_x','D8_exact','D8_z'],
    'rows':[[*r['box'][0],*r['box'][1],r['bond'],*(float('%.4e'%v) for v in (r['allowance'],r['x_D8'],r['exact_D8'],r['z_D8']))] for r in s['leaves']]}},open('spectra.json','w'))
f=open('heights.csv','w'); f.write('run,height,nodes,terms,params,max_bond,raw_bond,bond_cube_sum\n')
for g in ('sweep','round'):
    if not os.path.exists(g+'.json') or not os.path.getsize(g+'.json'): continue
    for i in json.load(open(g+'.json'))['inverse']:
        for r in i['rounds']: f.write(f"{i['rule']},{r['height']},{r['nodes']},{r['terms']},{r['params']},{r['max_bond']},{r['raw_bond']},{r['bond_cube_sum']:.4e}\n")
