import json,sys
for f in sys.argv[1:]:
    try: d=json.load(open(f))
    except Exception: print(f,'no json'); continue
    c=d['combine']; i=d['interpolation']
    print('==',f,'interp %.1fs patches %d %.1fG | combine %.1fs sum %d final %d params %.2gM %.1fG'%(i['seconds'],i['patches'],i['peak_rss_gib'],c['seconds'],max(l['largest_bond'] for l in c['levels']),c['largest_bond'],c['params']/1e6,c['peak_rss_gib']))
    for t in d['transforms']:
        s=[sum(m[k] for m in t['marks']) for k in(1,2,3,4)]
        print('  %s %.1fs (src %.1f sweep %.1f) mat %.1f qr %.1f svd %.1f rest %.1f | bond %d mpo %d inc %d params %.2gM %.1fG'%(t['axis'],t['seconds'],t['src_seconds'],t['sweep_seconds'],s[1],s[2],s[3],s[0]-sum(s[1:]),t['largest_bond'],t['operator_bond'],t['increment'],t['params']/1e6,t['peak_rss_gib']))
    if 'src_norm_loss' in d['transforms'][0]:
        T=d['transforms']; r=lambda v:('-' if v<0 else '')+'%.2e'%abs(v)**.5
        print('   norm check: src',*[r(t['src_norm_loss']) for t in T],'sweep',*[r(t['sweep_norm_loss']) for t in T],'| all src',r(sum(t['src_norm_loss'] for t in T)),'| total',r(sum(t['src_norm_loss']+t['sweep_norm_loss'] for t in T)))
    print('  ',d['errors'])
