import json,math,sys
C=lambda c:c['project']+c['norm']+c['sweep']+c['check']
def fit(rows):  # least squares slope of log(seconds per compression) against log(bond of the sum)
    p=[(math.log(b),math.log(t)) for b,t in rows if b>=40 and t>0]
    n=len(p); mx=sum(a for a,_ in p)/n; my=sum(b for _,b in p)/n
    return sum((a-mx)*(b-my) for a,b in p)/sum((a-mx)**2 for a,_ in p)
out=[]
for R in(11,12,13):
    i=json.load(open(f'R{R}.json'))['inverse'][0]; B=i['box_times']; rs=i['rounds']
    S=[b for b in B if b['splits']]; U=[b for b in B if not b['splits']]; J=[r for r in rs]
    d=dict(R=R,merge_cpu=sum(r['node_seconds'] for r in rs),plan=sum(r['plan_seconds'] for r in rs),chi3=i['bond_cube_sum'],roundtrip=i['roundtrip_error_vs_input'])
    for n,X in(('unsplit',U),('split',S)):
        d[n]=dict(boxes=len(X),splits=sum(b['splits'] for b in X),seconds=sum(b['seconds'] for b in X),add=sum(b['add'] for b in X),
          **{k:sum(C(b[k]) for b in X) for k in('whole','kept','tested')},counts={k:sum(b[k]['count'] for b in X) for k in('whole','kept','tested')},
          transient3=sum(b['transient']**3 for b in X))
    d['join']=dict(tries=sum(r['join_tries'] for r in rs),accepted=sum(r['joins'] for r in rs),add=sum(r['join_add_seconds'] for r in rs),accepted_s=sum(C(r['join_accepted']) for r in rs),rejected_s=sum(C(r['join_rejected']) for r in rs))
    cl=[b[k] for b in B for k in('whole','kept','tested')]+[r[k] for r in rs for k in('join_accepted','join_rejected')]
    d['steps']={k:sum(c[k] for c in cl) for k in('project','norm','sweep','check','count','attempts')}
    d['add_all']=d['unsplit']['add']+d['split']['add']+d['join']['add']
    d['exponent_whole']=fit([(b['transient'],C(b['whole'])) for b in B if b['pair']])
    d['heights']=[dict(height=r['height'],cpu=r['node_seconds'],splits=r['splits'],split_boxes=sum(b['seconds'] for b in S if b['height']==r['height']),whole=sum(C(b['whole']) for b in B if b['height']==r['height'])) for r in rs]
    d['split_boxes']=[dict(height=b['height'],transient=b['transient'],bond=b['bond'],splits=b['splits'],boxes=b['boxes'],seconds=b['seconds'],whole=C(b['whole']),kept=C(b['kept']),tested=C(b['tested'])) for b in S]
    d['single_vs_pair']={n:dict(n=len(X),s=sum(b['seconds'] for b in X)) for n,X in(('pair',[b for b in B if b['pair']]),('single',[b for b in B if not b['pair'] and b['height']]),('level0',[b for b in B if not b['height']]))}
    # Per class of compression; `retry` is the estimated time of the attempts beyond one per box, at the mean cost of an attempt.
    classes={'unsplit':[b['whole'] for b in U],'split_whole':[b['whole'] for b in S],'split_kept':[b['kept'] for b in S],'split_tested':[b['tested'] for b in S],'join_accepted':[r['join_accepted'] for r in rs],'join_rejected':[r['join_rejected'] for r in rs]}
    d['classes']={n:dict({k:sum(x[k] for x in c) for k in('count','attempts','project','norm','sweep','check')},retry=sum((x['sweep']+x['check'])*(x['attempts']-x['count'])/x['attempts'] for x in c if x['attempts']>x['count'])) for n,c in classes.items()}
    out.append(d)
json.dump(out,open('split-timers.json','w'),indent=1)
