import json,os
RS=[R for R in(11,12,13) if os.path.exists(f'R{R}.json') and os.path.getsize(f'R{R}.json')]
g=lambda v:[round(b/a,2) for a,b in zip(v,v[1:])]
def part(t,k):  # height 0, heights 1-3, heights >= 4
    v=[x[k] for x in t['rounds']]; return [v[0],sum(v[1:4]),sum(v[4:])]
def cubes(h): return sum(int(b)**3*n for b,n in h.items())
out={'forward':{},'inverse':{}}
for R in RS:
    d=json.load(open(f'R{R}.json')); f,t=d['forward'],d['tight_forward']
    for n,x in(('1e-4',f),('1e-5',t)):
        out['forward'].setdefault(n,[]).append(dict(R=R,error=x.get('error_vs_input_dft'),guaranteed=x['guaranteed_error'],final=x['final'],same_patches=x.get('same_patches'),level0_bond=x['level0_raw']['max_bond'],level0_seconds=x['level0_seconds'],merge_seconds=x['merge_seconds'],finish_seconds=x['finish_seconds'],merge_cpu=sum(r['node_seconds'] for r in x['rounds']),boxes=x['boxes'],chi3=x['bond_cube_sum']))
    for i in d['inverse']:
        N=i['input']['leaves']; b=i['node_budget']
        out['inverse'].setdefault(i['r_input'],[]).append(dict(R=R,patches=N,r_bond=i['input']['max_bond'],r_params=i['input']['params'],r_bonds=i['input']['bonds'],forward_error=i.get('rounded_vs_input_dft') or f['error_vs_input_dft'],level0_bond=i['level0_raw']['max_bond'],level0_bonds=i['level0_raw']['bonds'],level0_chi3_per_patch=cubes(i['level0_raw']['bonds'])/N,above64=sum(n for k,n in i['level0_raw']['bonds'].items() if int(k)>64),floor=b['phi']*b['input_error'],allowance=i['absolute_tolerance'],
          boxes=part(i,'active'),chi3=part(i,'bond_cube_sum'),cpu=part(i,'node_seconds'),level0_seconds=i['level0_seconds'],merge_seconds=i['merge_seconds'],bonds_by_height=[x['max_bond'] for x in i['rounds']],transient_by_height=[x['transient'] for x in i['rounds']],
          error=i['error_vs_inverse_dft'],roundtrip=i['roundtrip_error_vs_input'],final={k:i['final'][k] for k in('regions','max_bond','params')},final_split={k:v for k,v in i['final_split'].items() if k!='fermi'}))
json.dump(out,open('forward-tolerance.json','w'),indent=1)
for n,o in out['forward'].items(): print(n,[(x['R'],x['final']['regions'],x['final']['max_bond'],x['final']['params'],x['level0_bond'],round(x['merge_cpu']),x['error'],x['guaranteed'],round(x['level0_seconds']+x['merge_seconds']+x['finish_seconds'])) for x in o])
for n,o in out['inverse'].items():
    print('\n'+n)
    for k in('patches','r_bond','r_params','forward_error','level0_bond','level0_chi3_per_patch','above64','level0_seconds','merge_seconds','error','roundtrip','floor'):
        v=[x[k] for x in o]; print('  %-22s'%k,['%.4g'%y for y in v],g(v) if all(v) else '')
    for k in('boxes','chi3','cpu'):
        T=[sum(x[k]) for x in o]; print('  %-22s'%(k+' total'),['%.4g'%y for y in T],g(T))
        for j,h in enumerate(('h0','h1-3','h4+')):
            v=[x[k][j] for x in o]; print('  %-22s'%(k+' '+h),['%.4g'%y for y in v],g(v) if all(v) else '')
    print('  bonds R last',o[-1]['bonds_by_height'],o[-1]['transient_by_height']); print('  split',[(x['final_split']['regions'],x['final_split']['params'],x['final_split']['max_bond']) for x in o])
