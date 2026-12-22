"""Figures of tensor4all-meta#194: spectra and bond by height, from spectra.json and heights.csv."""
import csv, json, os
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
D=os.path.dirname(os.path.abspath(__file__)); d=json.load(open(D+"/spectra.json"))
BLUE,ORANGE,GREEN,TEXT,T2,GRID="#2a78d6","#eb6834","#1baf7a","#191919","#666666","#e6e6e6"
def style(ax,title,x,y):
    ax.set_title(title,fontsize=10,color=TEXT,loc="left"); ax.set_xlabel(x,color=T2,fontsize=9); ax.set_ylabel(y,color=T2,fontsize=9)
    ax.grid(color=GRID,lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=T2,labelsize=8)
    for s in("top","right"): ax.spines[s].set_visible(False)
tail=lambda s:np.sqrt(np.cumsum(np.array(s)[::-1]**2)[::-1])
fig,axes=plt.subplots(2,2,figsize=(11,8.4),layout="constrained")
r,p=d["root"],d["peak"]
sets=[(r,[("x","input x",GREEN,"-"),("exact","exact inverse of y",ORANGE,"-"),("z","computed inverse z",BLUE,"--")],60,f"Root, leaf and cut with bond {r['bond']}",1e-4),
      (p,[("exact_term_from_Fx","exact, from Fx (no forward error)",GREEN,"-"),("exact_term","exact, from the computed y",ORANGE,"-"),("term","computed term",BLUE,"--")],300,f"Height {p['height']}, term with bond {p['bond']}",1e-7)]
for i,(e,lines,n,title,lo) in enumerate(sets):
    for j,(f,what) in enumerate(((lambda s:np.array(s),r"$\sigma_i$"),(tail,"tail norm $D(q)$"))):
        ax=axes[i,j]
        for key,label,color,ls in lines:
            v=f(e[key][:n]); ax.semilogy(np.arange(len(v))+(1-j),np.where(v>lo/10,v,np.nan),color=color,ls=ls,lw=2,label=label)
        ax.axvline(8,color=T2,lw=1,ls=":")
        ax.text(8,.97," 8",transform=ax.get_xaxis_transform(),color=T2,fontsize=8,va="top")
        if j: ax.axhline(e["allowance"],color=T2,lw=1,ls="--"); ax.text(.98,e["allowance"],"local allowance",transform=ax.get_yaxis_transform(),ha="right",va="bottom",fontsize=8,color=T2)
        ax.set_ylim(bottom=lo/3); style(ax,title,"i" if not j else "q (kept rank)",what)
    axes[i,0].legend(frameon=False,fontsize=8,loc="upper right")
fig.suptitle("s1, R = 12, T = 0.00625: singular values at the baseline tolerance 1e-4",fontsize=11,color=TEXT)
fig.savefig(D+"/spectra-R12.png",dpi=140)
runs=defaultdict(list)
for q in csv.DictReader(open(D+"/heights.csv")): runs[q["run"]].append(int(q["max_bond"]))
groups=[[k for k in runs if "~" not in k],["oracle"]+[k for k in runs if "~" in k]]; groups=[g for g in groups if len(g)>1]
fig,axes=plt.subplots(1,len(groups),figsize=(5.6*len(groups),4),sharey=True,squeeze=False,layout="constrained")
ramp=["#0b2f5c","#1f5fae","#4a90dd","#8dbbec","#c0d8f3"]
for ax,g in zip(axes[0],groups):
    kind="~" if any("~" in k for k in g) else "@"
    for k,c in zip(g,ramp):
        ax.plot(runs[k],color=c,lw=2,marker="o",ms=4,label=k.split(kind)[1] if kind in k else ("no extra rounding" if kind=="~" else "1e-4 (baseline)"))
    style(ax,"Extra rounding of y, inverse tolerance 1e-4" if kind=="~" else "Inverse tolerance, y unchanged","merge height (0 = Level 0, 16 = root)","max retained bond")
    ax.legend(frameon=False,fontsize=8,title="rounding" if kind=="~" else "tolerance",title_fontsize=8)
fig.savefig(D+"/bond-by-height-R12.png",dpi=140)
