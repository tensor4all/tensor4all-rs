# Compares cap 155 (../splittime) with cap 256 (here); writes cap-256.json.
import json,math
C=lambda c:c['project']+c['norm']+c['sweep']+c['check']
out={}
for cap,D in((155,'../splittime'),(256,'.')):
    for R in(11,12,13):
        i=json.load(open(f'{D}/R{R}.json'))['inverse'][0]; B=i['box_times']; rs=i['rounds']; n=len(rs)
        S=[b for b in B if b['splits']]; U=[b for b in B if not b['splits']]; M=[b for b in B if b['height']]
        s=lambda k:sum(r[k] for r in rs)
        d=dict(R=R,heights=n,unsplit=sum(C(b['whole']) for b in U),split_whole=sum(C(b['whole']) for b in S),split_kept=sum(C(b['kept']) for b in S),split_tested=sum(C(b['tested']) for b in S),
          join_accepted=sum(C(r['join_accepted']) for r in rs),join_rejected=sum(C(r['join_rejected']) for r in rs),add=sum(b['add'] for b in B)+s('join_add_seconds'),total=s('node_seconds'),
          first=sum(C(b['whole']) for b in B),first_merges=sum(C(b['whole']) for b in M),sum3=sum(b['transient']**3 for b in M),
          # estimated time of second attempts in the first compressions at heights >= 1
          first_merges_repeat=sum((b['whole']['sweep']+b['whole']['check'])*(b['whole']['attempts']-b['whole']['count'])/b['whole']['attempts'] for b in M if b['whole']['attempts']),
          boxes_split=len(S),splits=s('splits'),over_cap_bonds=sorted(b['bond'] for b in S),join_tries=s('join_tries'),joins=s('joins'),
          boxes=i['boxes'],chi2=i['bond_square_sum'],chi3=i['bond_cube_sum'],peak_live=i['peak_live_params'],
          bound=i['error_bound']/i['absolute_tolerance'],error=i['error_vs_inverse_dft'],roundtrip=i['roundtrip_error_vs_input'],guaranteed=i['guaranteed_error'],
          regions=i['final']['regions'],final_params=i['final']['params'],final_bond=i['final']['max_bond'],
          split32={k:v for k,v in i['final_split'].items() if k!='fermi'},merge_wall=i['merge_seconds'],level0_wall=i['level0_seconds'],total_wall=i['total_seconds'],
          attempts=sum(b[k]['attempts'] for b in B for k in('whole','kept','tested')),
          retry=sum((x['sweep']+x['check'])*(x['attempts']-x['count'])/x['attempts'] for b in B for x in(b['whole'],b['kept'],b['tested']) if x['attempts']>x['count']),
          by_height=[dict(height=r['height'],cpu=r['node_seconds'],boxes=r['active'],sum_bond=max(b['transient'] for b in B if b['height']==r['height']),compressed_bond=max(b['bond'] for b in B if b['height']==r['height']),kept_bond=r['kept_bond'],splits=r['splits'],sum3=sum(b['transient']**3 for b in B if b['height']==r['height'] ),chi3=r['bond_cube_sum'],live=r['live_params']) for r in rs])
        out.setdefault(str(cap),[]).append(d)
json.dump(out,open('cap-256.json','w'),indent=1)
if __name__=='__main__':
    g=lambda v:[round(v[i+1]/v[i],2) if v[i] else None for i in(0,1)]
    for cap,ds in out.items():
        print('CAP',cap)
        for k in('heights','unsplit','split_whole','split_kept','split_tested','join_accepted','join_rejected','add','total','first','first_merges','sum3','boxes_split','splits','over_cap_bonds','join_tries','joins','boxes','chi2','chi3','peak_live','bound','error','roundtrip','guaranteed','regions','final_params','final_bond','merge_wall','total_wall','retry'):
            v=[d[k] for d in ds]; print(' ',k,v if isinstance(v[0],list) else ['%.4g'%x for x in v],'' if isinstance(v[0],list) else g(v))
        for k in('total','first_merges','sum3','chi2','chi3','boxes'):
            v=[d[k]/d['heights'] for d in ds]; print('  per height',k,['%.4g'%x for x in v],g(v))
        print('  ns per sum^3',[d['first_merges']/d['sum3']*1e9 for d in ds],'total',[d['total']/d['sum3']*1e9 for d in ds])
        print('  split32',[(d['split32']['regions'],d['split32']['params'],d['split32']['max_bond'],'%.3g'%d['split32']['error_vs_inverse_dft'],'%.3g'%d['split32']['roundtrip_error_vs_input'],round(d['split32']['seconds'],1)) for d in ds])
        for d in ds:
            print('  R',d['R'],'h:sum/compressed/boxes/cpu',' '.join(f"{h['height']}:{h['sum_bond']}/{h['compressed_bond']}/{h['boxes']}/{h['cpu']:.1f}" for h in d['by_height']))
