"""Freeze all 550,000 public and private forecasts. No test labels/weights are read."""
import os,time,hashlib,pickle,zlib
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
from features import source, features
start=time.time()
def log(*args):print(round(time.time()-start,2),*args,flush=True)
def doscore(x):
    tree=np.mean([m.predict(x,raw_score=True,num_threads=2) for m in trees],axis=0)
    Z=qt.transform(x)
    Z=np.column_stack([np.clip(np.nan_to_num(Z),-3.5,3.5),np.isnan(x[:,bad]).astype('float32')])
    n=[]
    for m in nets:
        p=m.predict_proba(Z)[:,1].clip(1e-6,1-1e-6)
        n.append(np.log(p/(1-p)))
    return .55*tree+.45*np.mean(n,axis=0)
# Read only the 30 observables and fields identifying eligible events.
trees=[lgb.Booster(model_file=f'tree{i}.txt') for i in range(5)]
nets=[pickle.load(open(f'net{i}.pkl','rb')) for i in range(5)]
bad,qt=pickle.load(open('prep.pkl','rb'))
frac=float(Path('threshold.txt').read_text())
sel=lambda x:x.startswith(('PRI_','DER_')) or x in ('EventId','KaggleSet')
out=[]
with open(source,'rb') as z:
    for df in pd.read_csv(z,compression='gzip',chunksize=50000,usecols=sel):
        df=df[df.KaggleSet.isin(['v','b'])].copy()
        if df.empty:continue
        ids=df.EventId.to_numpy()
        p=doscore(features(df))
        out.append(pd.DataFrame(dict(EventId=ids,raw=p)))
        log('event blocks',len(out))
assert os.stat(source).st_size==65630848 and zlib.adler32(Path(source).read_bytes())==0xe4717bbe
f=pd.concat(out).sort_values('EventId')
assert f.shape==(550000,2) and f.EventId.is_unique and np.isfinite(f.raw).all()
f['RankOrder']=f.raw.rank(method='first').astype('int32')
f['Class']=np.where(f.RankOrder>len(f)-round(frac*len(f)),'s','b')
f[['EventId','RankOrder','Class']].to_csv('submission.csv',index=False)
H=hashlib.sha256(Path('submission.csv').read_bytes()).hexdigest()
Path('lock.txt').write_text(H)
log('Frozen',H,frac,f.Class.value_counts().to_dict())
