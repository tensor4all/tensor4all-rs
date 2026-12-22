"""Recovered k patches for three join rules, s1, R = 12, T = 0.00625 (tensor4all-meta#194).

A row of the JSON is [dx, x, dy, y, bond, params, crosses xi = 0, min |xi|, points with |xi| <= pi T].
"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
D=os.path.dirname(os.path.abspath(__file__)); d=json.load(open(D+"/fermi-R12.json")); T=0.00625
TEXT,T2,EDGE,FS="#191919","#666666","#222222","#e8590c"; ZOOM=(0.25,0.5,0.875,1.125)
cmap=LinearSegmentedColormap.from_list("blue",["#f7fafe","#c3daf6","#5f9de6"])
def outlines(rows):
    for dx,vx,dy,vy,*_ in rows:
        a,b=2/2**dx,2/2**dy; x,y=vx*a,vy*b; yield [(x,y),(x+a,y),(x+a,y+b),(x,y+b),(x,y)]
names=[("32+j","Sibling joins (baseline)"),("32+y+j","Sibling joins, ky refined first"),("32+a","Joins along either axis")]
fig,axes=plt.subplots(2,3,figsize=(14.5,10.2),layout="constrained")
for c,(key,title) in enumerate(names):
    for r,b in enumerate([(0,2,0,2),ZOOM]):
        ax=axes[r,c]; x=np.linspace(b[0],b[1],1201); y=np.linspace(b[2],b[3],1201)
        xi=2*(np.cos(np.pi*x)[None]+np.cos(np.pi*y)[:,None])+1
        im=ax.pcolormesh(x,y,1/np.hypot(xi,np.pi*T),cmap=cmap,rasterized=True,norm=LogNorm(.2,1/(np.pi*T)),shading="nearest")
        ax.add_collection(LineCollection(list(outlines(d[key]["rows"])),colors=EDGE,linewidths=.4 if r==0 else .8))
        ax.contour(x,y,xi,levels=[0],colors=[FS],linewidths=1.3 if r==0 else 2)
        ax.set(xlim=b[:2],ylim=b[2:],aspect="equal"); ax.tick_params(colors=T2,labelsize=8)
        ax.set_xlabel(r"$k_x/\pi$",color=T2)
        if c==0: ax.set_ylabel(r"$k_y/\pi$",color=T2)
        ax.set_title(f"{title}: {len(d[key]['rows'])} patches" if r==0 else "Zoom on the dashed box",fontsize=10,color=TEXT,loc="left")
        if r==0: ax.add_patch(plt.Rectangle((ZOOM[0],ZOOM[2]),.25,.25,fill=False,ec=TEXT,lw=1.6,ls="--"))
cb=fig.colorbar(im,ax=axes,shrink=.5,pad=.01); cb.set_label(r"analytic $|G(k_x,k_y)|$ (log scale)",color=T2); cb.ax.tick_params(colors=T2,labelsize=8)
fig.legend(handles=[Line2D([],[],color=FS,lw=2,label=r"Fermi surface $\xi_k=0$"),Line2D([],[],color=EDGE,lw=.8,label="patch boundary")],loc="outside lower center",ncols=2,frameon=False,fontsize=9)
fig.savefig(D+"/any-axis-patches-R12.png",dpi=120)
