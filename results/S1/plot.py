"""Regenerate the 2 by 4 panels and data table from the archived S1 outputs."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator

out=Path(__file__).resolve().parent
src=out.parents[1]/'experiments'/'tit_S1_depth'
depths=[2,3,4,8,12,16,24,32]
groups=[('Dominant  (1–16)',1,17,['#64479e','#b5b5d7']),
        ('Bulk  (17–32)',17,33,['#bf3f02','#f26c17','#fca35d']),
        ('Zero  (33–end)',33,None,['#00491d','#0d7835','#97d493'])]
plt.rcParams.update({'font.size':11,'axes.titleweight':'bold','axes.edgecolor':'#a4a9b2','axes.spines.right':False,'axes.spines.top':False,'text.color':'#192e43','pdf.fonttype':42,'axes.axisbelow':True})
data={}
rows=[]
for L in depths:
    folder=src/f'L{L:02}'
    v,loss=[np.loadtxt(folder/(name+'.csv'),delimiter=',',skiprows=1) for name in ['eigenvalues','loss']]
    assert v.shape==(146,36*L+1) and (np.diff(v[:,1:],axis=1)<=0).all()
    assert v[-1,0]==loss[-1,0]==10000 and (loss[:,1]>0).all()
    data[L]=(v,loss)
    theory=L*.5**(2-2/L)
    rows.append([L,theory,1,theory-1,v[-1,16],v[-1,17],v[-1,16]-v[-1,17],v[-1,32]-v[-1,33],loss[-1,1]])
with (out/'endpoints.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow('L ideal_lambda16 ideal_lambda17 ideal_gap lambda16 lambda17 gap16_17 gap32_33 loss'.split())
    writer.writerows(rows)

def panels(kind,end):
    spec=kind=='eigenvalues'
    fig,axes=plt.subplots(2,4,figsize=(15,7.3))
    fig.subplots_adjust(left=.066,right=.982,top=.84,bottom=.115,hspace=.38,wspace=.24)
    fig.text(.066,.939,('Hessian eigenvalues' if spec else 'Training loss')+'   /   S1',fontsize=19,weight='bold')
    fig.text(.066,.893,f'Width 6     •     Rank 4     •     κ = 2     •     Steps 0–{end:,}',color='#465970',fontsize=12)
    if spec:
        fig.legend(handles=[Line2D([],[],color=c[0],lw=3,label=n) for n,_,_,c in groups],frameon=False,loc='upper right',bbox_to_anchor=(.985,.97),ncol=3)
    for ax,L in zip(axes.flat,depths):
        v,loss=data[L]
        if spec:
            a=v[v[:,0]<=end]
            for name,start,stop,colors in groups:
                y=a[:,start:stop].T
                cmap=LinearSegmentedColormap.from_list(name,colors)
                lines=np.stack([np.broadcast_to(a[:,0],y.shape),y],axis=-1)
                ax.add_collection(LineCollection(lines,colors=cmap(np.linspace(0,1,len(y))),linewidths=1.05))
            ax.set_ylim(-max(.15,.045*L),1.06*L)
            ax.yaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]))
        else:
            ax.plot(*loss[:end+1].T,color='#3584bb',lw=1.8)
            ax.set_yscale('log')
            ax.set_ylim(4e-13,1e-2)
            ax.set_yticks(10.**np.arange(-12,-1,2))
        ax.set_title(f'L = {L}',pad=6)
        ax.grid(axis='y',alpha=.26)
        if end==10000:
            ax.set_xscale('symlog',linthresh=10)
            ax.set_xticks([0,10,100,1000,10000],['0','10','100','1k','10k'])
            ax.xaxis.set_minor_locator(NullLocator())
        else:ax.set_xticks([0,250,500,750,1000])
        ax.set_xlim(0,end)
    fig.supylabel('Eigenvalues' if spec else 'Loss (log scale)',x=.009,fontsize=13)
    fig.supxlabel('Training Steps'+('  (linear to 10, logarithmic thereafter)' if end==10000 else ''),y=.025,fontsize=13)
    for ext in ['png','pdf']:fig.savefig(out/f'{kind}_{end}.{ext}',dpi=200)
    plt.close(fig)
for end in [1000,10000]:
    for kind in ['eigenvalues','loss']:panels(kind,end)
