"""Replay one held-out training fold from disk, before accessing any test records."""
from submit import *
from features import training
from sklearn.model_selection import StratifiedKFold
import sys
train=training()
tr,va=next(StratifiedKFold(n_splits=5,shuffle=True,random_state=112358).split(train,train.Label=='s'))
# Keep rows and columns exactly as presented at inference
D=train.iloc[va][[k for k in train if k.startswith(('PRI_','DER_'))]]
del train
for s in sys.argv[1:]:
    v=int(s)
    x=torch.from_numpy(prepare(D,v)[0])
    weights=[.12,.32,.56]
    p=netscore(x,[[retrieve(v,0,k) for k in range(3)]],weights)
    q=np.load(f'v{v}_oof.npy')[va]@np.array(weights)
    print('max replay deviation',abs(p-q).max())
    np.testing.assert_allclose(p,q,atol=2e-5)
    log('replayed',v)
