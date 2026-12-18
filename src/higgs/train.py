"""R1 models. LightGBM logits are reused in the R2 classifier."""
import os,time
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np, lightgbm as lgb
import pickle
import gc
from features import training, features, fraction
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import roc_auc_score
start=time.time()
def log(*text): print(int(time.time()-start),*text,flush=True)
train=training()
y=(train.Label=='s').to_numpy('int32')
w=train.KaggleWeight.to_numpy(float)
X=features(train)
del train
gc.collect()
log('Train features',X.shape)
# Balance the total physical weights of the two classes. No weights in the inputs.
sp=w/np.where(y,w[y==1].mean(),w[y==0].mean())
sp=sp.astype('float32')
cv=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=112358).split(X,y))
oof=np.zeros((len(y),2))
for i,(tr,va) in enumerate(cv):
    params=dict(objective='binary',num_leaves=31, min_data_in_leaf=140,
                min_sum_hessian_in_leaf=3.5, learning_rate=.062, feature_fraction=.67,
                bagging_fraction=.8, bagging_freq=1, lambda_l2=2.4, max_bin=191,
                deterministic=True, force_col_wise=True, seed=271828+i,
                num_threads=2, verbosity=-1)
    ds=lgb.Dataset(X[tr],label=y[tr],weight=sp[tr])
    model=lgb.train(params,ds,num_boost_round=395)
    model.save_model(f'tree{i}.txt')
    oof[va,0]=model.predict(X[va],num_threads=2,raw_score=True)
    del model,ds
    gc.collect()
    log('tree fit',i)
np.save('cv_tree.npy',oof[:,0])
log('tree auc',roc_auc_score(y,oof[:,0],sample_weight=w))
fraction(y,w,oof[:,0])
# Rank-normalized MLP, preserve missingness and discrete jet multiplicity.
bad=np.isnan(X).any(axis=0)
qt=QuantileTransformer(n_quantiles=512,subsample=100000,output_distribution='normal',random_state=341)
Z=qt.fit_transform(X)
Z=np.column_stack([np.clip(np.nan_to_num(Z),-3.5,3.5),np.isnan(X[:,bad]).astype('float32')])
del X
gc.collect()
pickle.dump((bad,qt),open('prep.pkl','wb'))
for i,(tr,va) in enumerate(cv):
    clf=MLPClassifier(hidden_layer_sizes=(128,96,64),activation='relu',batch_size=512,alpha=.09,
                      learning_rate_init=.002,max_iter=15,tol=0,random_state=10101+i)
    clf.fit(Z[tr],y[tr],sample_weight=sp[tr])
    pickle.dump(clf,open(f'net{i}.pkl','wb'))
    p=clf.predict_proba(Z[va])[:,1].clip(1e-6,1-1e-6)
    oof[va,1]=np.log(p/(1-p))
    log('neural fit',i)
log('net auc',roc_auc_score(y,oof[:,1],sample_weight=w))
fraction(y,w,oof[:,1])
np.save('oof.npy',oof)
blend=.55*oof[:,0]+.45*oof[:,1]
log('blend auc',roc_auc_score(y,blend,sample_weight=w))
frac=fraction(y,w,blend)
open('threshold.txt','w').write(str(frac))
log('selected upper fraction',frac)
