import json,sys
sys.path.insert(0,'.')
C=lambda c:c['project']+c['norm']+c['sweep']+c['check']
def row(t):
    B=t['box_times'];rs=t['rounds'];S=[b for b in B if b['splits']];M=[b for b in B if b['height']]
    s=lambda k:sum(r[k] for r in rs)
    return dict(leaves=t['input']['leaves'],in_bond=t['input']['max_bond'],heights=len(rs),l0_bond=t['level0_raw']['max_bond'],l0_seconds=t['level0_seconds'],
     unsplit=sum(C(b['whole']) for b in B if not b['splits']),split_whole=sum(C(b['whole']) for b in S),split_kept=sum(C(b['kept']) for b in S),split_tested=sum(C(b['tested']) for b in S),
     join_accepted=sum(C(r['join_accepted']) for r in rs),join_rejected=sum(C(r['join_rejected']) for r in rs),total=s('node_seconds'),first=sum(C(b['whole']) for b in B),
     sum3=sum(b['transient']**3 for b in M),sum_bond=max([b['transient'] for b in M] or [0]),compressed_bond=max(b['bond'] for b in B),boxes_split=len(S),splits=s('splits'),
     boxes=t['boxes'],chi2=t['bond_square_sum'],chi3=t['bond_cube_sum'],live=t['peak_live_params'],merge_wall=t['merge_seconds'],
     err_before=t.get('error_before_final_split') or t.get('error_vs_inverse_dft'),err_after=t['final_split'].get('error_vs_input_dft') or t['final_split'].get('error_vs_inverse_dft'),roundtrip=t['final_split'].get('roundtrip_error_vs_input'),
     regions=t['final_split']['regions'],params=t['final_split']['params'],split_seconds=t['final_split']['seconds'],
     cpu_h=[round(r['node_seconds'],1) for r in rs],nodes_h=[r['nodes'] for r in rs],boxes_h=[r['active'] for r in rs],bond_h=[f"{max(b['transient'] for b in B if b['height']==r['height'])}/{max(b['bond'] for b in B if b['height']==r['height'])}" for r in rs])
if __name__=='__main__':
    D=[json.load(open(f's1-R{R}.json')) for R in(11,12,13)]
    for n,g in(('forward',lambda d:d['forward']),('inverse',lambda d:d['inverse'][0])):
        X=[row(g(d)) for d in D]; print(n)
        for k in X[0]:
            v=[x[k] for x in X]
            if isinstance(v[0],list):
                for x in v: print('  ',k,x)
            else: print('  %-15s'%k,['%.4g'%y if y is not None else '-' for y in v],[round(v[i+1]/v[i],2) if v[i] else None for i in(0,1)])
