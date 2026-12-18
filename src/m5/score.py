"""Score the frozen forecasts on the final 28 M5 days. Run after forecast.py."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from prepare import load
from forecast import R, digest, MODELS
GROUPS=[[],['state_id'],['store_id'],['cat_id'],['dept_id'],['state_id','cat_id'],
        ['state_id','dept_id'],['store_id','cat_id'],['store_id','dept_id'],['item_id'],
        ['state_id','item_id'],['item_id','store_id']]
NAMES=['Total','Estado','Loja','Categoria','Departamento','Estado × categoria',
       'Estado × departamento','Loja × categoria','Loja × departamento',
       'Produto','Produto × estado','Produto × loja']
def rollup(ids,w,level,cols):
    weight=w.loc[w.Level_id.eq('Level'+str(level))].copy()
    ix=pd.MultiIndex.from_frame(weight[['Agg_Level_1','Agg_Level_2']])
    assert ix.is_unique
    keys=pd.MultiIndex.from_arrays([ids[cols[0]] if cols else ['Total']*len(ids),
                                    ids[cols[1]] if len(cols)>1 else ['X']*len(ids)])
    code=ix.get_indexer(keys)
    assert code.min()>=0 and len(np.unique(code))==len(weight)
    D=csr_matrix((np.ones(len(ids),dtype=np.int32),(code,np.arange(len(ids)))),shape=(len(weight),len(ids)))
    assert abs(weight.weight.sum()-1)<1e-7
    return D,weight
def scale(D,y):
    # Exclude all differences before and including the jump to the first sale.
    out=[]
    for start in range(0,D.shape[0],1024):
        v=D[start:start+1024]@y
        t=(v>0).argmax(1)
        diff=np.diff(v.astype(float),axis=1)
        diff[np.arange(diff.shape[1])[None,:]<t[:,None]]=0
        out.append(np.sum(diff**2,axis=1)/(diff.shape[1]-t))
    s=np.concatenate(out)
    assert (s>0).all() and np.isfinite(s).all()
    return s
def targets(ids):
    with ZipFile('data/m5.zip') as z,z.open('sales_test_evaluation.csv') as f:
        test=pd.read_csv(f)
    assert test.iloc[:,:5].equals(ids)
    assert test.columns[5:].tolist()==[f'd_{j}' for j in range(1942,1970)]
    actual=test.iloc[:,5:].to_numpy(float)
    win=pd.read_csv('data/winner.zip',index_col='id')
    order=ids.item_id+'_'+ids.store_id+'_evaluation'
    assert win.index.is_unique and win.shape==(60980,28) and win.columns.tolist()==[f'F{i}' for i in range(1,29)]
    champion=win.loc[order].to_numpy()
    assert np.isfinite(champion).all() and np.isfinite(actual).all()
    return actual,champion
def reference(sheet,method):
    df=pd.read_excel('data/scores.xlsx',sheet_name='Accuracy-'+sheet+' (AL)',header=1,index_col=0)
    return df.loc[method].iloc[:13].to_numpy(float)
def main():
    for line in (R/'forecast_sha256.txt').read_text().splitlines():
        expected,path=line.split('  ')
        assert digest(path)==expected,path
    ids,y,cal=load()
    actual,champion=targets(ids)
    wt=pd.read_csv('data/weights_evaluation.csv')
    f={'YJ_STU':champion,**dict(np.load(R/'forecasts.npz'))}
    assert len(wt)==42840 and set(f)==set(MODELS) | {'YJ_STU'}
    daily=pd.DataFrame({'date':cal.date.iloc[-28:].values,'actual':actual.sum(0),
                        **{k:v.sum(0) for k,v in f.items()}})
    daily.to_csv(R/'daily.csv',index=False,float_format='%.8f')
    by_level=[]; groups=[]; direct=[]
    for level,cols in enumerate(GROUPS,1):
        D,w=rollup(ids,wt,level,cols)
        s=scale(D,y)
        t=D@actual
        res={'level':level,'aggregation':NAMES[level-1],'count':len(w)}
        for k,v in f.items():
            z=D@v
            rmsse=np.sqrt(np.mean((z-t)**2,axis=1)/s)
            res[k]=np.dot(w.weight,rmsse)
            if level<10:
                w[k]=rmsse
        if level in (2,4):
            file='llm_states' if level==2 else 'llm_categories'
            raw=pd.read_csv('src/'+file+'.csv',index_col=0)[w.Agg_Level_1].values.T
            rmsse=np.sqrt(np.mean((raw-t)**2,axis=1)/s)
            direct.append({'level':level,'aggregation':NAMES[level-1],'llm_raw':np.dot(w.weight,rmsse),
                           'hybrid':res['hybrid'],'YJ_STU':res['YJ_STU'],'bottomup':res['bottomup']})
        by_level.append(res)
        if level<10: groups.append(w)
    df=pd.DataFrame(by_level)
    df['ES_bu']=reference('Benchmarks','ES_bu')[:-1]
    df.to_csv(R/'levels.csv',index=False,float_format='%.12f')
    pd.concat(groups).to_csv(R/'group_rmsse.csv',index=False,float_format='%.12f')
    pd.DataFrame(direct).to_csv(R/'direct.csv',index=False,float_format='%.12f')
    avg=df.iloc[:,3:].mean()
    out=[]
    for k in avg.index:
        row={'method':k,'WRMSSE':avg[k],'relative_to_winner_pct':100*(avg[k]/avg.YJ_STU-1)}
        if k in f:
            a=daily[k].values
            err=a-daily.actual.values
            row.update(total=a.sum(),bias_units=err.sum(),bias_pct=100*err.sum()/daily.actual.sum(),
                       total_mae=np.abs(err).mean(),total_rmse=np.sqrt(np.mean(err**2)),
                       days_better_than_winner=int((abs(err)<abs(daily.YJ_STU-daily.actual)).sum()))
        out.append(row)
    summary=pd.DataFrame(out).sort_values('WRMSSE')
    summary.to_csv(R/'summary.csv',index=False,float_format='%.12f')
    print('Actual',daily.actual.sum())
    print(df.to_string(index=False));print(summary.to_string(index=False))
    print(pd.DataFrame(direct))
    checks=[]
    for name,official in [('YJ_STU',reference('Top50','YJ_STU')),('seasonal',reference('Benchmarks','sNaive'))]:
        computed=np.r_[df[name].to_numpy(),avg[name]]
        print(name,'computed - reference',computed-official)
        for k,a,b in zip([*range(1,13),'overall'],computed,official):
            checks.append(dict(model=name,level=k,local=a,official=b,difference=a-b))
    v=pd.DataFrame(checks)
    v.to_csv(R/'verification.csv',index=False,float_format='%.15g')
    assert v.difference.abs().max()<1e-6
if __name__=='__main__':
    main()
