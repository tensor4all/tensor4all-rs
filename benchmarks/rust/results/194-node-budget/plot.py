"""Node budgets of the fixed-oracle inverse (tensor4all-meta#194), from heights.csv and summary.csv."""
import csv, os
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D=os.path.dirname(os.path.abspath(__file__)); T,T2,G="#191919","#666666","#e6e6e6"
C={"oracle":("#2a78d6","norm-proportional (current)"),"oracle-equal":("#eb6834","equal"),"oracle-floor:0.25":("#eda100","floor, 25% share"),"oracle-floor:0.5":("#1baf7a","floor, 50% share")}
def style(ax,t,x,y):
    ax.set_title(t,fontsize=10,color=T,loc="left"); ax.set_xlabel(x,color=T2,fontsize=9); ax.set_ylabel(y,color=T2,fontsize=9); ax.grid(color=G,lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=T2,labelsize=8)
    for s in("top","right"): ax.spines[s].set_visible(False)
h=defaultdict(list)
for r in csv.DictReader(open(D+"/heights.csv")): h[r["run"]].append(r)
fig,a=plt.subplots(1,3,figsize=(15,4.4),layout="constrained")
for k,(c,l) in C.items():
    a[0].plot([int(r["max_bond"]) for r in h[k]],color=c,lw=2,marker="o",ms=4,label=l)
    a[1].semilogy([float(r["bond_cube_sum"]) for r in h[k]],color=c,lw=2,marker="o",ms=4,label=l)
style(a[0],"Max retained bond, tolerance 1e-4","merge height (16 = root)","bond"); style(a[1],r"$\Sigma\chi^3$ by height, tolerance 1e-4","merge height (16 = root)",r"$\Sigma\chi^3$")
a[0].legend(frameon=False,fontsize=8)
pts=defaultdict(list)
for r in csv.DictReader(open(D+"/summary.csv")):
    b,_,t=r["run"].partition("@"); pts[b].append((float(r["err_roundtrip"]),float(r["sum_chi3"]),t or "1e-4"))
for k,p in pts.items():
    p.sort(); c,l=C[k]; a[2].loglog([q[0] for q in p],[q[1] for q in p],color=c,lw=2,marker="o",ms=6,label=l)
    if k in("oracle","oracle-floor:0.5"):
        for e,w,t in p: a[2].annotate(t,(e,w),textcoords="offset points",xytext=(6,5),fontsize=8,color=T2)
a[2].axvline(1e-4,color=T2,lw=1,ls="--"); a[2].text(1.05e-4,.02,"target",transform=a[2].get_xaxis_transform(),fontsize=8,color=T2)
style(a[2],"Work against round-trip error (labels: inverse tolerance)",r"$\|z-x\|/\|x\|$",r"total $\Sigma\chi^3$")
fig.savefig(D+"/budget-R12.png",dpi=130)
