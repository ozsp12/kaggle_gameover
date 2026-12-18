"""M5-U. Calendar-corrected residual and count-distribution forecasts."""
from pathlib import Path
import os,sys,hashlib
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.path.insert(0,'../../m5/src')
import numpy as np
import pandas as pd
from scipy.stats import nbinom
from scipy.special import ndtri
from scipy.ndimage import uniform_filter1d
import bottomup
from score import rollup, GROUPS
Q=np.array([.005,.025,.165,.25,.5,.75,.835,.975,.995])
root=Path('../../m5')
ids=pd.read_csv(root/'cache/ids.csv')
wt=pd.read_csv(root/'data/weights_evaluation.csv')
train=np.load(root/'cache/train.npy',mmap_mode='r')
mu=np.load(root/'results/forecasts.npz')['bottomup']
cal=pd.read_csv(root/'data/calendar.csv')
def aggregates():
    for l,cols in enumerate(GROUPS,1):
        d,w=rollup(ids,wt,l,cols)
        yield l,d,w
def department_profiles():
    _,d,w=list(aggregates())[8]
    totals=d@train
    states=w.Agg_Level_1.str[:2].values
    designs={s:bottomup.design(cal,s) for s in ['CA','TX','WI']}
    idx=pd.MultiIndex.from_frame(w[['Agg_Level_1','Agg_Level_2']]).get_indexer(pd.MultiIndex.from_frame(ids[['store_id','dept_id']]))
    profiles=bottomup.calendar_factors(1941,designs,states,totals)
    return totals,states,designs,idx,profiles
def residuals(totals,states,designs,idx):
    # Retrospective 4-week origins. Estimate the dispersion of calendar forecasts from pre-cutoff periods.
    n=1941
    errors={k:[] for k in range(1,10)}
    aggs=list(aggregates())[:9]
    dep_map={l:np.zeros((len(w),len(totals))) for l,_,w in aggs}
    for l,d,w in aggs:
        for j in range(len(totals)):
            b=d@(idx==j).astype(int)
            dep_map[l][:,j]=b/(idx==j).sum()
    for o in range(n-28*22,n,28):
        p=bottomup.calendar_factors(o,designs,states,totals)
        # Improve calibration by excluding closure and near-closure dates.
        valid=((cal.event_name_1.iloc[:o+28].fillna('')!='Christmas') & (cal.event_name_1.iloc[:o+28].fillna('')!='Thanksgiving')).to_numpy()
        adj=totals[:,:o]/p[:,:o]
        base=sum(a*adj[:,o-k:o][:,valid[o-k:o]].mean(axis=1) for k,a in [(14,.20),(28,.45),(56,.25),(84,.10)])
        pred=base[:,None]*p[:,o:o+28]
        for l,d,w in aggs:
            test=dep_map[l]@totals[:,o:o+28]
            exp=dep_map[l]@pred
            logres=np.log((test+.5)/(exp+.5))
            errors[l].append(logres[:,valid[o:o+28]])
    return {l:np.hstack(v) for l,v in errors.items()}

def upper(model,errors):
    # Robust central log scale. Use Student-like tails by a small empirical correction.
    logz=errors-np.median(errors,axis=1,keepdims=True)
    mad=np.median(np.abs(logz),axis=1)/.67448975
    sd=.65*mad+.35*np.std(np.clip(logz,-2.6*mad[:,None],2.6*mad[:,None]),axis=1)
    scale=.88*sd
    horizon=np.linspace(.945,1.055,28)
    z=ndtri(Q)
    z=z*(1+.035*np.maximum(0,np.abs(z)-.8)**2)
    s=scale[:,None,None]*horizon[None,:,None]
    ans=model[:,:,None]*np.exp(s*z[None,None,:]-0.5*s*s)
    return np.maximum(0,np.round(ans))

def lower(model,y,profile):
    # Shrink local overdispersion toward a count-dependent empirical prior.
    # Use the most recent 364 days, with a calendar- and level-adjusted mean.
    yy=y[:,-364:].astype(float)
    pp=profile[:,-364:]
    v=yy/pp
    rate=uniform_filter1d(v,43,axis=1)
    expected=np.maximum(.005,rate*pp)
    # Temper the contribution from isolated promotions.
    sq=np.minimum((yy-expected)**2,36*(expected+0.5)+3*expected**2)
    active=expected>.01
    tot=(expected*active).sum(1)
    a=tot/np.maximum(1,active.sum(1))
    prior=1.19+.11*np.power(a,.85)
    dispersion=(sq.sum(1)*1.075+45*prior)/(tot+45)
    dispersion=np.clip(.91*dispersion+.09*prior,1.01,6+a*.32)
    disp=(dispersion[:,None]-1)*np.power(np.clip(model/np.maximum(.05,a[:,None]),.2,4.),.3)
    r=model/disp
    prob=1/(1+disp)
    return nbinom.ppf(Q[None,None,:],r[:,:,None],prob[:,:,None])

def fit():
    totals,states,designs,idx,profiles=department_profiles()
    err=residuals(totals,states,designs,idx)
    for l,d,w in aggregates():
        model=d@mu
        if l<=9:
            q=upper(model,err[l])
        else:
            q=np.empty((len(w),28,9))
            for i in range(0,len(w),700):
                dx=d[i:i+700]
                row,col=dx.nonzero()
                # Weighted mixture of department profiles across stores.
                exposure=train[col,-84:].mean(1)+.1
                z=np.zeros((dx.shape[0],364))
                np.add.at(z,row,profiles[idx[col],1941-364:1941]*exposure[:,None])
                z/=np.bincount(row,weights=exposure)[:,None]
                q[i:i+700]=lower(model[i:i+700],dx@train,z)
        assert (np.diff(q,axis=2)>=0).all() and np.isfinite(q).all() and q.min()>=0
        np.save(f'quantiles{l}.npy',q.astype(np.float32))
        print('locked',l,q.shape,flush=True)
    names=['fit.py']+[f'quantiles{l}.npy' for l in range(1,13)]
    Path('frozen.sha256').write_text(''.join(hashlib.sha256(Path(name).read_bytes()).hexdigest()+'  '+name+'\n' for name in names))
if __name__=='__main__':fit()
