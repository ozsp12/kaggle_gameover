"""Kaggle private test evaluation only. No optimization in this script."""
from pathlib import Path
from features import ams,source
from hashlib import sha256
import numpy as np,pandas as pd,math,json
h=sha256(Path('submission.csv').read_bytes()).hexdigest()
assert h==Path('lock.txt').read_text()
t=pd.read_csv(source,usecols=['EventId','KaggleSet','KaggleWeight','Label'])
assert t.KaggleSet.value_counts().to_dict()=={'t':250000,'b':100000,'v':450000,'u':18238}
p=pd.read_csv('submission.csv')
assert p.EventId.is_unique and p.RankOrder.is_unique
assert set(p.Class)=={'s','b'}
assert p.loc[p.Class=='s','RankOrder'].min()>p.loc[p.Class=='b','RankOrder'].max()
assert set(p.EventId)==set(t[t.KaggleSet.isin(['b','v'])].EventId)
d=t[t.KaggleSet=='v'].merge(p,on='EventId',validate='1:1')
assert len(d)==450000
s,b=[d.loc[(d.Class=='s') & (d.Label==cl),'KaggleWeight'].sum() for cl in ['s','b']]
v=ams(s,b)
# Cross-check in scalar arithmetic using the published definition.
z={cl:math.fsum(r.KaggleWeight for r in d.itertuples() if r.Label==cl and r.Class=='s') for cl in ['s','b']}
s1,b1=z['s'],z['b']+10
v1=math.sqrt(2*((s1+b1)*math.log(1+s1/b1)-s1))
assert abs(v1-v)<1e-10
report=dict(competition='Higgs Boson Machine Learning Challenge',kaggle='https://www.kaggle.com/competitions/higgs-boson',leaderboard='https://www.kaggle.com/c/higgs-boson/leaderboard',source='https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8',winner='Gábor Melis',winner_score=3.805812461763439,metric='AMS ↑',private_score=v,second_check=v1,selected=int((d.Class=='s').sum()),s=s,b=b,private_n=len(d),training_n=250000,submission_sha256=h)
print(json.dumps(report,ensure_ascii=False,indent=2))
Path('result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
