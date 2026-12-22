import json
D={R:json.load(open(f'scale{R}.json'))['inverse']+json.load(open(f'match{R}.json'))['inverse'] for R in(11,12,13)}
g=lambda v:[round(b/a,2) for a,b in zip(v,v[1:])]; out={}
for i in range(6):
    ts=[D[R][i] for R in D]; n=ts[0]['rule']; s=lambda t,k:sum(x[k] for x in t['rounds'])
    out[n]=[dict(R=R,level0_bond=t['level0_raw']['max_bond'],level0_error=t['application_error_bound'],allowance=t['absolute_tolerance'],phi=t['node_budget']['phi'],boxes=s(t,'active'),chi2=s(t,'bond_square_sum'),chi3=s(t,'bond_cube_sum'),merge_cpu=s(t,'node_seconds'),merge=t['merge_seconds'],level0=t['level0_seconds'],peak_live_params=t['peak_live_params'],cpu_by_height=[x['node_seconds'] for x in t['rounds']],splits_by_height=[x['splits'] for x in t['rounds']],bonds_by_height=[x['max_bond'] for x in t['rounds']],transient_by_height=[x['transient'] for x in t['rounds']],err=t['error_vs_inverse_dft'],roundtrip=t['roundtrip_error_vs_input'],final_split={k:v for k,v in t['final_split'].items() if k!='fermi'}) for R,t in zip(D,ts)]
    o=out[n]; print('%-28s'%n,'rt',['%.2e'%x['roundtrip'] for x in o],'inv',['%.2e'%x['err'] for x in o],'cpu',['%.0f'%x['merge_cpu'] for x in o],g([x['merge_cpu'] for x in o]),'χ³',g([x['chi3'] for x in o]),'phi',['%.2f'%x['phi'] for x in o],'L0/allow',['%.2f'%(x['level0_error']/x['allowance']) for x in o],'h1-3 share R13 %.2f'%(sum(o[2]['cpu_by_height'][1:4])/o[2]['merge_cpu']))
json.dump(out,open('level0-size.json','w'),indent=1)
