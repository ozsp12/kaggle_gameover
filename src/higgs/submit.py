"""No labels or weights are exposed when building the final 550,000 candidates."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
import hashlib,json,time,zlib
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from net import Net,normalize,prepare,score
import lightgbm as lgb
from features import features,source
R1 = Path('../r1')
start=time.time()
def log(*args):print(round(time.time()-start,1),*args,flush=True)
def retrieve(variant,fold,state):
    payload=torch.load(f'v{variant}_fold{fold}_{state}.pt',map_location='cpu',weights_only=True)
    model=Net(*payload['args'])
    model.load_state_dict(payload['state'])
    return (model.eval(),*(payload[k] for k in ('mu','sd','sym','shifts','ns')))
def netscore(X,models,weights):
    p=np.zeros(len(X))
    for fold in models:
        mu,sd=fold[0][1:3]
        Z=normalize(X,mu,sd)
        for weight,(model,_,_,sym,shifts,ns) in zip(weights,fold):
            p+=weight*score(model,Z,sym,shifts,ns)/len(models)
    return p
def run():
    assert not Path('result.json').exists() and not Path('lock.txt').exists()
    assert zlib.adler32(Path(source).read_bytes())==0xe4717bbe
    spec=json.loads(Path('spec.json').read_text())
    log(spec)
    coeff=dict(zip(spec['methods'],spec['logit_coeff'][1:]))
    if coeff['tree']>0:
        trees=[lgb.Booster(model_file=str(R1/f'tree{i}.txt')) for i in range(5)]
    nets={key:[[retrieve(int(key[1:]),i,k) for k in range(3)] for i in range(5)] for key in coeff if key.startswith('v') and coeff[key]>0}
    log('Loaded')
    usecols=lambda k:k.startswith(('PRI_','DER_')) or k in ('EventId','KaggleSet')
    parts=[]
    for df in pd.read_csv(source,chunksize=100000,usecols=usecols):
        df=df[df.KaggleSet.isin(['b','v'])].copy()
        if df.empty:continue
        z=np.full(len(df),spec['logit_coeff'][0])
        if coeff['tree']>0:
            u=features(df)
            for m in trees:
                z+=m.predict(u,num_threads=2,raw_score=True)*(coeff['tree']/5)
            del u
        for name,models in nets.items():
            X=torch.from_numpy(prepare(df,int(name[1:]))[0])
            z+=coeff[name]*netscore(X,models,spec['epochs'])
            del X
        parts.append(pd.DataFrame(dict(EventId=df.EventId.to_numpy(),raw=z)))
        log('chunk',len(parts),len(df))
    p=pd.concat(parts,ignore_index=True).sort_values('EventId')
    assert len(p)==550000 and np.isfinite(p.raw).all() and p.EventId.is_unique
    p['RankOrder']=p.raw.rank(method='first').astype('int32')
    p['Class']=np.where(p.RankOrder>len(p)-round(spec['frac']*len(p)),'s','b')
    p[['EventId','RankOrder','Class']].to_csv('submission.csv',index=False)
    h=hashlib.sha256(Path('submission.csv').read_bytes()).hexdigest()
    Path('lock.txt').write_text(h)
    log('Sealed submission',h)
if __name__=='__main__':run()
