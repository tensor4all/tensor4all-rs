import json,sys
for f in sys.argv[1:]:
    print('==',f)
    for l in open(f):
        if not l.startswith('{'): 
            if 'rror' in l or l.startswith('input'): print(l.strip()[:200])
            continue
        d=json.loads(l); e=d['errors']
        for n in('forward','inverse'):
            t=d[n]
            if 'steps' not in t: print(d['rule'],n,t['src_seconds']+t['sweep_seconds'],t['output'],e); continue
            cpu=sum(p['src_seconds']+p['sweep_seconds'] for s in t['steps'] for p in s['parts'])
            print('%-19s thr %d %s wall %.2f parts-sum %.2f contr %.2f qr %.2f svd %.2f | bonds %s | mpo %s | params %d | err %.2e rt %.2e'%(d['rule'],d['threads'],n[:3],t['wall_seconds'],cpu,t['contraction_seconds'],t['qr_seconds'],t['svd_seconds'],[max(p['max_bond'] for p in s['parts']) for s in t['steps']],[s['operator_bond'][0] for s in t['steps']],t['output']['params'],e['forward_vs_input_dft' if n=='forward' else 'inverse_vs_dft'],e['roundtrip_vs_input']))
