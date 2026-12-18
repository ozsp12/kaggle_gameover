"""Training-only data shown to the category forecaster."""
from prepare import load
import pandas as pd
import numpy as np

def history():
    ids, y, cal = load()
    daily=cal[['date','snap_CA','snap_TX','snap_WI','event_name_1','event_name_2']].copy()
    cats = ['FOODS','HOUSEHOLD','HOBBIES']
    for cat in cats:
        daily[cat]=np.r_[y[ids.cat_id==cat].sum(axis=0),np.repeat(np.nan,28)]
    daily['day']=cal.date.dt.strftime('%a')
    daily['snap']=cal.snap_CA*100+cal.snap_TX*10+cal.snap_WI
    daily['event']=cal.event_name_1.fillna('')+' '+cal.event_name_2.fillna('')
    return daily,cats
if __name__=='__main__':
    d,cats=history()
    print(d.loc[(d.date.between('2015-05-17','2015-06-23'))|(d.date>='2016-04-01'),['date','day','snap',*cats,'event']].to_string(index=False))
    print(d[d.date.dt.year>=2013].set_index('date')[cats].resample('W').mean().dropna().round().tail(72))
    for e in ['MemorialDay',"Father's day"]:
        for i in d.index[d.event.str.contains(e)][:-1]:
            print(d.loc[i-2:i+2,['date','day','snap',*cats,'event']].to_string(index=False))
    print('Means per weekday, late May & early June, ratio to month before Memorial Day')
    for i in d.index[d.event.str.contains('MemorialDay')][:-1]:
        a=d.loc[i-35:i-8].groupby('day')[cats].mean().loc[['Mon','Tue','Wed','Thu','Fri','Sat','Sun']].values
        w=d.loc[i-7:i+20,cats].values/np.tile(a,(4,1))
        if i==d.index[d.event.str.contains('MemorialDay')][0]:
            arr=[w]
        else:arr.append(w)
    print(np.round(np.concatenate([np.mean(arr,axis=0),np.median(arr,axis=0),np.mean(arr,axis=0)*np.tile(d.iloc[1913:1941].groupby('day')[cats].mean().loc[['Mon','Tue','Wed','Thu','Fri','Sat','Sun']].values,(4,1))],axis=1),2).tolist())
    print(d.iloc[1871:1941].groupby(['day',d.date.dt.day<=15])[cats].mean().round())

def calendar_reference(d,cats):
    """A simple calendar aid, fitted to log sales through May 22 only."""
    from sklearn.linear_model import Ridge
    n=len(d)-28
    t=np.arange(len(d))
    x=pd.DataFrame(index=d.index)
    for f,scale in ((d.day,3.0),(d.date.dt.day,0.7),(d.date.dt.month,0.55)):
        x=pd.concat([x,scale*pd.get_dummies(f,dtype=float)],axis=1)
    for i in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,30,31]:
        x['d'+str(i)]=(d.date.dt.day==i)*0.35
    for h in [-2,-1,0,1,2]:
        x=pd.concat([x, pd.get_dummies(d.event.str.strip().replace('',np.nan).shift(h),dtype=float)*(1.6 if h==0 else .85)],axis=1)
    for scale in (42,125):
        for k in range(0,n,scale):
            x=pd.concat([x,pd.DataFrame({f'trend{k}':np.exp(-0.5*((t-k)/scale)**2)*(.28 if scale==42 else 1.5)})],axis=1)
    for h in range(3):
        x=pd.concat([x,pd.DataFrame({f'pay{h}':(d.date+pd.Timedelta(days=h)).dt.day.isin([1,15]).astype(float)*(d.date.dt.dayofweek==4)})],axis=1)
    train=d.iloc[:n][cats].values
    w=np.exp((t[:n]-n)/580)*(train[:,0]>9000)
    x=x.values
    model=Ridge(alpha=0.48).fit(x[:n], np.log(np.maximum(1,train)),sample_weight=w)
    pred=np.exp(model.predict(x))
    adj=np.mean(train[-35:]/pred[n-35:n],axis=0)
    return pd.DataFrame(np.round(pred[n:]*adj).astype(int),columns=cats,index=d.date[n:])
if __name__=='__main__':
    print(calendar_reference(d,cats))

def price_signals():
    ids,y,c=load()
    p=pd.read_csv('data/sell_prices.csv',dtype={'item_id':'category','store_id':'category','sell_price':'float32','wm_yr_wk':'int32'})
    mask=p.wm_yr_wk>=11610
    pr=p.loc[mask].pivot(index=['item_id','store_id'],columns='wm_yr_wk',values='sell_price').reindex(pd.MultiIndex.from_frame(ids[['item_id','store_id']]))
    r=pr.divide(pr.loc[:,11612:11616].mean(axis=1),axis=0).fillna(1).to_numpy()
    for k in ids.cat_id.unique():
        i=(ids.cat_id==k).values
        w=y[i,-35:].mean(axis=1)
        print(k,pd.DataFrame({'wk':pr.columns,'price_index':np.average(r[i],weights=w,axis=0),'discount_pct':np.average(r[i]<.95,weights=w,axis=0),'increase_pct':np.average(r[i]>1.05,weights=w,axis=0)}).round(4))
if __name__=='__main__':
    price_signals()
