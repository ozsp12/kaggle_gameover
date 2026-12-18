"""Higgs Boson ML Challenge. Only use the original 30 input fields."""
import numpy as np
import pandas as pd
import os
source = os.environ.get('HIGGS_DATA', 'higgs.csv.gz')
def training():
    df=pd.read_csv(source,nrows=250000)
    assert len(df)==250000 and df.KaggleSet.eq('t').all()
    return df
def features(df):
    f={k:v.to_numpy('float32') for k,v in df.items() if k.startswith('DER') or k.startswith('PRI')}
    assert len(f)==30
    for z in f.values():z[z<-900]=np.nan
    # Radians are always differences, so rotating the entire detector changes nothing.
    a,b,m,j,k=(f['PRI_'+u] for u in ('tau_pt','lep_pt','met','jet_leading_pt','jet_subleading_pt'))
    u,v,h,l=(f['PRI_'+t+'_eta'] for t in ('tau','lep','jet_leading','jet_subleading'))
    p,q,r,s,t=(f.pop('PRI_'+a+'_phi') for a in ('tau','lep','met','jet_leading','jet_subleading'))
    sign=np.sign(u)
    for x in ('tau','lep','jet_leading','jet_subleading'):
        tag='PRI_'+x+'_eta'
        f[tag]=f[tag]*sign
    for tag,th in [('tl',p-q),('tm',p-r),('lm',q-r),('tj',p-s),('lj',q-s),('jm',s-r),('jk',s-t),('tk',p-t),('lk',q-t)]:
        f['cos_'+tag]=np.cos(th)
    for tag,ea,eb in [('tl',u,v),('tj',u,h),('lj',v,h),('tk',u,l),('lk',v,l)]:
        f['deta_'+tag]=np.abs(ea-eb)
    f['tm_mass']=np.sqrt(2*a*m*(1-f['cos_tm']))
    f['lt_mass']=np.sqrt(2*a*b*(1-f['cos_tl']))
    f['lep_jet_mass']=np.sqrt(2*j*b*(np.cosh(h-v)-f['cos_lj']))
    f['tau_jet_mass']=np.sqrt(2*j*a*(np.cosh(h-u)-f['cos_tj']))
    f['min_jetmass']=np.minimum(f['lep_jet_mass'],np.sqrt(2*k*b*(np.cosh(l-v)-f['cos_lk'])))
    f['pt_ratio']=m/(a+b)
    f['pt_vis']=np.sqrt(np.maximum(a*a+b*b+2*a*b*f['cos_tl'],0))
    f['mt_total']=np.sqrt(f['tm_mass']**2+f['DER_mass_transverse_met_lep']**2+f['lt_mass']**2)
    f['missing_eta']=np.abs(u+v)
    f['balance']=f['DER_pt_tot']/np.sqrt(f['PRI_met_sumet'])
    f['met_snr']=m/np.sqrt(f['PRI_met_sumet'])
    f['transverse_activity']=f['PRI_met_sumet']-f['DER_sum_pt']
    f['soft_sum']=f['transverse_activity']+b
    f['vis_ratio']=f['DER_mass_vis']/f['DER_mass_MMC']
    f['tau_fraction']=a/(m+b)
    f['lep_fraction']=b/(m+a)
    f['mmc_vis_gap']=f['DER_mass_MMC']-f['DER_mass_vis']
    f['mass_gap']=f['DER_mass_MMC']-125
    f['vis_pt']=f['DER_mass_vis']+f['DER_pt_h']*.03
    f['met_proj_diff']=m*(f['cos_tm']-f['cos_lm'])
    f['met_proj_tau']=m*f['cos_tm']
    f['met_proj_lep']=m*f['cos_lm']
    f['zeta_perp']=np.abs(m*np.cos(r-(p+q)*.5))
    f['zeta_parallel']=m*np.cos(r-(p+q)*.5)*np.sign(np.cos((p-q)*.5))
    f['zeta_sub']=f['zeta_parallel']-.85*(a+b)*np.abs(np.cos((p-q)*.5))
    f['met_opp']=np.sin(p-r)*np.sin(q-r)
    # Collinear reconstruction of the momenta of the two unseen neutrino systems.
    dx=np.sin(p-q)
    nt=m*np.sin(r-q)/np.where(np.abs(dx)>1e-6,dx,np.nan)
    nl=m*np.sin(p-r)/np.where(np.abs(dx)>1e-6,dx,np.nan)
    f['nu_tau']=nt/a
    f['nu_lep']=nl/b
    f['mass_col']=np.sqrt(np.maximum(0,(1+nt/a)*(1+nl/b)))*f['DER_mass_vis']
    f['pt_sum']=a+b
    f['pt_jet3']=f['PRI_jet_all_pt']-j-k
    f['tau_central']=np.abs((2*u-h-l)/(np.abs(h-l)+.1))
    return np.column_stack(list(f.values())).astype('float32',copy=False)
def ams(s,b):
    return np.sqrt(2*((s+b+10)*np.log1p(s/(b+10))-s))
def fraction(y,w,p):
    from scipy.ndimage import gaussian_filter1d
    idx=np.argsort(-p)
    sig=(w*y)[idx].cumsum()
    bkg=(w*(1-y))[idx].cumsum()
    a=ams(sig,bkg)
    curve=gaussian_filter1d(a[::100],20)
    i=np.argmax(curve[100:630])+100
    print('train CV AMS',[(k/2500,round(curve[k],4)) for k in range(150,551,50)],flush=True)
    print('smoothed optimum',i/2500,curve[i],flush=True)
    return .8*(i/2500)+.2*.145
