"""Build and lock all candidate forecasts, without opening the targets or YJ_STU."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from prepare import load
from category_context import history,calendar_reference

R=Path('results')
STATES=['CA','TX','WI']
CATS=['FOODS','HOUSEHOLD','HOBBIES']
MODELS=['hybrid','bottomup','ridge_ipf','llm_share','half','seasonal']
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def targets(ids,y,cal):
    st=pd.read_csv('src/llm_states.csv',index_col=0,parse_dates=[0])
    ct=pd.read_csv('src/llm_categories.csv',index_col=0,parse_dates=[0])
    d,cols=history()
    for s in STATES:
        d[s]=np.r_[y[ids.state_id==s].sum(0),np.full(28,np.nan)]
    rc=calendar_reference(d,cols)
    rs=calendar_reference(d,STATES)
    for f in [st,ct,rs,rc]:
        assert (f.index==cal.date.iloc[-28:]).all() and (f.to_numpy()>0).all()
    pd.concat([rs,rc],axis=1).to_csv(R/'calendar_reference.csv')
    return (st[STATES].values.T,ct[CATS].values.T),(rs[STATES].values.T,rc[CATS].values.T)

def reconcile(x,st,ct,si,ci):
    """Equalize the two grand totals, then rake each daily 3 x 3 table."""
    total=(st.sum(0)+ct.sum(0))/2
    state=st*total/st.sum(0)
    cat=ct*total/ct.sum(0)
    z=np.zeros((3,3,28))
    np.add.at(z,(si,ci),x)
    assert (z>0).all()
    adj=z.copy()
    for _ in range(50):
        adj*=(state/adj.sum(1))[:,None,:]
        adj*=(cat/adj.sum(0))[None,:,:]
        if np.abs(adj.sum(1)-state).max()<1e-9:
            break
    res=x*(adj/z)[si,ci]
    for idx,margins in ((si,state),(ci,cat)):
        check=np.zeros_like(margins)
        np.add.at(check,idx,res)
        np.testing.assert_allclose(check,margins,rtol=1e-10)
    return res

def main():
    R.mkdir(exist_ok=True)
    ids,y,cal=load()
    si=pd.Index(STATES).get_indexer(ids.state_id)
    ci=pd.Index(CATS).get_indexer(ids.cat_id)
    llm,ridge=targets(ids,y,cal)
    f={}
    f['bottomup']=np.load('cache/bottomup.npy')
    f['hybrid']=reconcile(f['bottomup'],*llm,si,ci)
    f['ridge_ipf']=reconcile(f['bottomup'],*ridge,si,ci)
    f['half']=(f['bottomup']+f['hybrid'])/2
    # Disaggregate using recent sales only. Shrink weekday means to the overall mean.
    last=y[:,-56:].reshape(len(y),8,7)
    shares=0.75*last.mean(axis=(1,2))[:,None]+0.25*last.mean(axis=1)
    f['llm_share']=reconcile(np.tile(shares,(1,4)),*llm,si,ci)
    f['seasonal']=np.tile(y[:,-7:],(1,4))
    assert set(MODELS)==set(f)
    for name in MODELS:
        a=f[name]
        assert a.shape==(30490,28) and np.isfinite(a).all() and a.min()>=0
        print(name, round(a.sum()), np.rint(a.sum(0)).astype(int))
    np.savez_compressed(R/'forecasts.npz',**f)
    frame=pd.DataFrame(f['hybrid'],columns=[f'F{i}' for i in range(1,29)])
    frame.insert(0,'id',ids.item_id+'_'+ids.store_id+'_evaluation')
    frame.to_csv(R/'M5_previsoes.csv',index=False,float_format='%.10f')
    paths=['src/llm_categories.csv','src/llm_states.csv','src/forecast.py','src/bottomup.py',
           'src/category_context.py','src/prepare.py','results/forecasts.npz','results/M5_previsoes.csv']
    (R/'forecast_sha256.txt').write_text(''.join(f'{digest(p)}  {p}\n' for p in paths))
    print((R/'forecast_sha256.txt').read_text())
if __name__=='__main__':
    main()
