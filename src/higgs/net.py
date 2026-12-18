"""R2 paired experiments. Variant 0 uses process classes, variant 1 binary targets."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
import numpy as np, time, gc, math, sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from features import training,ams
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
def prepare(df,variant):
    full={k:v.to_numpy(float) for k,v in df.items() if k.startswith(('PRI_','DER_'))}
    assert len(full)==30
    for z in full.values():z[z<-900]=np.nan
    a,b,m,j,k=(full['PRI_'+u] for u in ('tau_pt','lep_pt','met','jet_leading_pt','jet_subleading_pt'))
    u,v,h,l=(full['PRI_'+t+'_eta'] for t in ('tau','lep','jet_leading','jet_subleading'))
    p,q,r,s,t=(full['PRI_'+a+'_phi'] for a in ('tau','lep','met','jet_leading','jet_subleading'))
    f={}
    for name,z in full.items():
        if name.startswith('PRI_') and name.endswith(('_phi','_eta')): continue
        if name in ('DER_met_phi_centrality','DER_lep_eta_centrality','DER_prodeta_jet_jet','DER_deltaeta_jet_jet','DER_deltar_tau_lep','PRI_jet_num'):
            f[name]=z
        elif name=='DER_pt_ratio_lep_tau':
            f[name]=np.log(z)
        else:f[name]=np.log1p(z/10)
    f['mmc_missing']=np.isnan(full['DER_mass_MMC'])
    f['zeroj']=full['PRI_jet_num']==0
    f['onej']=full['PRI_jet_num']==1
    f['twoj']=full['PRI_jet_num']==2
    f['threej']=full['PRI_jet_num']==3
    f['deta']=np.abs(u-v)
    f['suma']=np.abs(u+v)
    f['sinTL']=np.abs(np.sin(p-q))
    f['cosTL']=np.cos(p-q)
    f['cosTM']=np.cos(p-r)
    f['cosLM']=np.cos(q-r)
    f['tm_mass']=np.log1p(np.sqrt(2*a*m*(1-f['cosTM']))/10)
    f['pt_vis']=np.log1p(np.sqrt(np.maximum(a*a+b*b+2*a*b*f['cosTL'],0))/10)
    f['mt_total']=np.log1p(np.sqrt(2*a*m*(1-f['cosTM'])+2*a*b*(1-f['cosTL'])+2*m*b*(1-f['cosLM']))/10)
    f['balance']=np.arcsinh(full['DER_pt_tot']/np.sqrt(full['PRI_met_sumet']))
    f['met_snr']=np.arcsinh(m/np.sqrt(full['PRI_met_sumet']))
    f['activity']=np.arcsinh((full['PRI_met_sumet']-full['DER_sum_pt'])/40)
    f['ratio']=np.log(full['DER_mass_vis']/full['DER_mass_MMC'])
    f['jet3']=np.log1p(np.maximum(0,full['PRI_jet_all_pt']-j-k)/10)
    f['tau_central']=np.arcsinh(np.abs((2*u-h-l)/(np.abs(h-l)+.1)))
    f['jetmass']=np.arcsinh((full['DER_mass_jet_jet']**2-2*j*k*(np.cosh(h-l)-np.cos(s-t)))/(1+j*np.cosh(h)/(k*np.cosh(l))+k*np.cosh(l)/(j*np.cosh(h)))/35)
    f['taumass']=np.arcsinh((full['DER_mass_vis']**2-2*a*b*(np.cosh(u-v)-np.cos(p-q)))/(1+b*np.cosh(v)/a/np.cosh(u)))
    f['etaangle']=np.abs(np.cos((p-q)*.5))
    f['proj']=np.arcsinh(m*np.cos(r-(p+q)*.5)*np.sign(np.cos((p-q)*.5))/10)
    f['tau_eta']=np.abs(u)
    f['lep_eta']=np.abs(v)
    if variant in [0,2]:
        for tag,ea,eb,p1,p2,r1,r2 in [('tj',u,h,a,j,p,s),('lj',v,h,b,j,q,s),('tk',u,l,a,k,p,t),('lk',v,l,b,k,q,t)]:
            f['deta_'+tag]=np.abs(ea-eb)
            f['mass_'+tag]=np.log1p(np.sqrt(2*p1*p2*(np.cosh(ea-eb)-np.cos(r1-r2)))/10)
        f['cos_jk']=np.cos(s-t)
        f['cos_mj']=np.cos(r-s)
        f['cos_mt']=np.cos(r-t)
    # Semi-canonical frame. Rotate to the lepton, augment transverse and beam reflections.
    yy=[];zz=[]
    for tag,pt,eta,phi in [('t',a,u,p),('l',b,v,q),('m',m,None,r),('j',j,h,s),('k',k,l,t)]:
        if tag!='l':
            f[tag+'x']=np.arcsinh(pt*np.cos(phi-q)/30)
            yy.append(len(f));f[tag+'y']=np.arcsinh(pt*np.sin(phi-q)/20)
        if eta is not None:
            zz.append(len(f));f[tag+'z']=np.arcsinh(pt*np.sinh(eta)/45)
            zz.append(len(f));f[tag+'eta']=eta
    x=np.column_stack(list(f.values())).astype('float32')
    return x, yy,zz
class Net(nn.Module):
    def __init__(self,n,targets,width,depth,drop):
        super().__init__()
        stack=[]
        for i in range(depth):
            stack.extend([nn.Linear(n,width,bias=False),nn.BatchNorm1d(width),nn.SiLU(),nn.Dropout(drop)])
            n=width
        self.layers=nn.Sequential(*stack,nn.Linear(n,targets))
    def forward(self,x):
        return self.layers(x)
def train_target(y,w,variant):
    sw=w/np.where(y,w[y==1].mean(),w[y==0].mean())
    if variant==1:
        return 1-y,sw,np.zeros(2),1
    # Split into simulation components. Weight attenuation is restored exactly on prediction.
    t=np.select([w<.0016,w<.003,w<.020,w<.1,w<.5,np.isclose(w,.744056),np.isclose(w,1.681611),np.isclose(w,1.454848),w<3],list(range(9)),9)
    assert np.all((t<3)==y)
    adjust=np.bincount(t,weights=sw)/np.bincount(t)
    adjust=adjust**(.8 if variant==0 else .5)
    return t,sw/adjust[t],np.log(adjust),3
@torch.no_grad()
def score(model,x,sym,shifts,ns):
    model.eval()
    out=[]
    for batch in x.split(4096):
        vals=[]
        for rot in sym:
            prob=F.softmax(model(batch*rot)+shifts,dim=1)
            vals.append(prob[:,:ns].sum(dim=1))
        mu=torch.stack(vals).mean(0).clamp(1e-7,1-1e-7)
        out.append(torch.logit(mu).numpy())
    return np.concatenate(out)
def stats(x,yy,zz):
    x=x.numpy()
    mu=np.nanmean(x,axis=0)
    mu[yy+zz]=0
    sd=np.sqrt(np.nanmean((x-mu)**2,axis=0)).clip(.01)
    sym=np.ones((4,len(mu)),dtype='float32')
    sym[1,yy]=-1; sym[2,zz]=-1; sym[3]=sym[1]*sym[2]
    return torch.tensor(mu),torch.tensor(sd),torch.tensor(sym)
def normalize(x,mu,sd):
    return torch.nan_to_num((x-mu)/sd).clamp_(-5,5)
def train(variant):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from scipy.ndimage import gaussian_filter1d
    start=time.time()
    def log(*s):print(round(time.time()-start,2),*s,flush=True)
    tag=f'v{variant}_'
    train=training();y=(train.Label=='s').to_numpy('int32');w=train.KaggleWeight.to_numpy(float)
    x,yy,zz=prepare(train,variant);X=torch.from_numpy(x)
    del train;gc.collect()
    t,wt,adj,ns=train_target(y,w,variant)
    shifts=torch.tensor(adj,dtype=torch.float32)
    Y=torch.tensor(t,dtype=torch.int64)
    W=torch.tensor(wt,dtype=torch.float32)
    cv=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=112358).split(y,y))
    width,depth,drop,epochs,bs=[(128,4,.055,30,1024),(96,4,.0,26,1536),(160,4,.05,28,1024)][variant]
    log('start',X.shape,width,depth,drop,epochs,bs)
    oof=np.zeros((len(y),3))
    for fold,(tr,va) in enumerate(cv):
        torch.manual_seed(20261217+fold+10*variant)
        model=Net(x.shape[1],len(shifts),width,depth,drop)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01,foreach=True)
        lr=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=(.007 if variant==1 else .0055),epochs=epochs,steps_per_epoch=math.ceil(len(tr)/bs),pct_start=.18,cycle_momentum=False,div_factor=7,final_div_factor=15)
        mu,sd,sym=stats(X[tr],yy,zz)
        Z=normalize(X,mu,sd)
        val=Z[va]
        inds=torch.tensor(tr)
        c=0
        for epoch in range(1,epochs+1):
            model.train()
            order=inds[torch.randperm(len(tr))]
            for indices in order.split(bs):
                zx=Z[indices]*sym[torch.randint(4,(len(indices),))]
                out=model(zx)
                loss=(F.cross_entropy(out,Y[indices],reduction='none')*W[indices]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                lr.step()
            if epoch%5==0:log(f'fold {fold} epoch {epoch}')
            if epoch in (epochs-8,epochs-4,epochs):
                q=score(model,val,sym,shifts,ns)
                oof[va,c]=q
                log('cv',fold,epoch,roc_auc_score(y[va],q,sample_weight=w[va]))
                torch.save(dict(args=(x.shape[1],len(shifts),width,depth,drop),state=model.state_dict(),mu=mu,sd=sd,sym=sym,shifts=shifts,ns=ns),f'{tag}fold{fold}_{c}.pt')
                c+=1
        np.save(f'{tag}oof.npy',oof)
        del optimizer,lr,model,Z,val
    for k,pr in enumerate([*oof.T,oof.mean(axis=1)]):
        idx=np.argsort(-pr)
        a=ams((w*y)[idx].cumsum(),(w*(1-y))[idx].cumsum())
        curve=gaussian_filter1d(a[::100],20)
        i=np.argmax(curve[100:630])+100
        log('train',k,roc_auc_score(y,pr,sample_weight=w),curve[i],i/2500)
if __name__=='__main__':
    train(int(sys.argv[1]))
