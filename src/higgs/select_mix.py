"""Choose mixture and cutoff on training-only OOF, the submitted predictions are not loaded."""
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from features import training,ams
from pathlib import Path
import json,sys
df=training()
y=(df.Label=='s').to_numpy(float); w=df.KaggleWeight.to_numpy()
del df
sw=w/np.where(y,w[y>0].mean(),w[y==0].mean())
R1=np.load('../r1/oof.npy')
# Keep final three snapshots and average their logits, with more mass on the final checkpoint.
d={'tree':R1[:,0]}
vs=[int(s) for s in sys.argv[1:]]
for var in vs:
    raw=np.load(f'v{var}_oof.npy')
    assert raw.shape==(250000,3) and np.all(np.isfinite(raw)) and np.all(np.abs(raw).sum(1)>0)
    d['v'+str(var)]=raw@np.array([.12,.32,.56])
assert len(vs)
N=len(vs)
Z=np.column_stack([np.ones(len(y)),*d.values()])
def loss(x):
    return np.average(np.logaddexp(0,x)-y*x,weights=sw)
def calc(x):
    idx=np.argsort(-x)
    n=np.arange(1,len(y)+1)
    sig=(w*y)[idx].cumsum()
    bkg=(w*(1-y))[idx].cumsum()
    a=ams(sig,bkg)
    # Search broad smoothed plateau around the operating point.
    t=np.arange(50,len(y),100)
    a1=gaussian_filter1d(a[t-1],sigma=27)
    region=(t>=22500)&(t<=51500)
    p=region.nonzero()[0][0]+np.argmax(a1[region])
    print('AUC %.7f, loss %.8f, smoothed AMS %.6f at %.5f, raw %.6f'%(roc_auc_score(y,x,sample_weight=w),loss(x),a1[p],t[p]/len(y),a[t[p]-1]))
    print('profile',[(round(t[j]/len(y),4),round(float(a1[j]),4)) for j in range(250,500,10)])
    return a,a1,t
for k,v in d.items():
    print(k);calc(v)
print('R1 blend');calc(R1@np.array([.55,.45]))
# Regularized logistic stacking. Uses only out-of-fold predictions on training events.
prior=np.array([.0,.25,*([.75/N]*N)])
def f(a):
    p=Z@a
    err=(expit(p)-y)*sw
    penalties=np.array([0,*([1.2e-3]*(len(a)-1))])
    return loss(p)+.5*np.dot((a-prior)**2,penalties),Z.T@err/sw.sum()+(a-prior)*penalties
b=minimize(f,prior,jac=True,bounds=[(-.5,.5),(0,.65)]+[(.04,1.2)]*N,method='L-BFGS-B',options=dict(ftol=1e-11,gtol=1e-9))
assert b.success
print('Final',b.x)
logit=Z@b.x
a,broad,t=calc(logit)
# Estimate the centre of the high-AMS region. Smooth over scales 0.6 to 1.8 pp.
pts=[]
for u in [15,22,27,35,45]:
    curve=gaussian_filter1d(a[t-1],sigma=u)
    q=np.argmax(curve[225:515])+225
    pts.append(t[q]/len(y))
# Regularize toward R1's (training-only) choice.
frac=.8*np.median(pts)+.2*.149
frac=round(float(frac),4)
cv_raw=float(a[round(frac*len(y))-1])
cv_smooth=float(np.interp(frac,t/len(y),broad))
au=float(roc_auc_score(y,logit,sample_weight=w))
spec={'methods':list(d),'logit_coeff':list(b.x),'epochs':[.12,.32,.56],'frac':frac,'cv_raw':cv_raw,'cv_smooth':cv_smooth,'cut_candidates':pts,'auc':au,'cv_logloss':loss(logit)}
print(spec)
Path('spec.json').write_text(json.dumps(spec,indent=2))
