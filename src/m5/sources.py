"""Fetch the archives, extract training files only and check the Kaggle copy."""
import hashlib, sys, shutil, zipfile, csv
from pathlib import Path
import pandas as pd
import numpy as np
from prepare import load
from urllib.request import urlopen, Request

sources={
 'kaggle.zip':('https://api.kaggle.com/v1/datasets/download/aryayadav0513/m5-forecasting-accuracy','2674a757e6fbe2a07f4b60e2c268c8613b29103cea4e34674e53409df4eae698'),
 'm5.zip':('https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip','cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774'),
 'winner.zip':('https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/forecasts/0001%20YJ_STU.zip','760cea75b23e7e2877308254f926427687349258326102ba7caa0030facde8ce'),
 'scores.xlsx':('https://raw.githubusercontent.com/Mcompetitions/M5-methods/master/Scores%20and%20Ranks.xlsx','a1284eb1fd42214ae784366564c9780c1cb40c0694340468e389c9fd46432529')
}
files=['sales_train_evaluation.csv','calendar.csv','sell_prices.csv','weights_evaluation.csv']
data=Path('data')
def obtain():
    data.mkdir(exist_ok=True)
    for name,(url,expected) in sources.items():
        if name=='kaggle.zip' and '--skip-kaggle' in sys.argv:
            continue
        dest=data/name
        if not dest.exists():
            tmp=dest.with_suffix('.partial')
            with urlopen(Request(url,headers={'User-Agent':'M5-reproduction/1.0'}),timeout=150) as src,tmp.open('wb') as out:
                shutil.copyfileobj(src,out)
            tmp.replace(dest)
        digest=hashlib.sha256(dest.read_bytes()).hexdigest()
        if digest!=expected:
            raise ValueError('Source version changed: '+str(dest)+' sha256='+digest)
        print(name,digest)
    with zipfile.ZipFile(data/'m5.zip') as z:
        for name in files:
            z.extract(name,data)
    for name in ['ids.csv','train.npy']:
        (Path('cache')/name).unlink(missing_ok=True)

def compare():
    ids,y,cal=load()
    with zipfile.ZipFile(data/'kaggle.zip') as z:
        base='m5-forecasting-accuracy/'
        with z.open(base+files[0]) as inp:
            k=pd.read_csv(inp,dtype={f'd_{i}':np.int16 for i in range(1,1942)})
        assert k.iloc[:,1:6].equals(ids)
        assert list(k.columns[6:])==[f'd_{i}' for i in range(1,1942)]
        assert np.array_equal(k.iloc[:,6:].values,y)
        print(f'Kaggle • {y.size:,} training cells and all series identifiers match')
        del k
        with z.open(base+files[1]) as inp:
            k=pd.read_csv(inp,parse_dates=['date'])
            pd.testing.assert_frame_equal(k[cal.columns],cal)
        print('Calendar matches on all',len(cal),'dates')
        n=0
        with z.open(base+files[2]) as inp:
            a=pd.read_csv(inp,chunksize=200000)
            b=pd.read_csv(data/files[2],chunksize=200000)
            for l,r in zip(a,b,strict=True):
                pd.testing.assert_frame_equal(l,r,check_exact=True)
                n+=len(l)
        print('Weekly prices match on',n,'rows')
if __name__=='__main__':
    if '--compare-only' not in sys.argv: obtain()
    if '--skip-kaggle' not in sys.argv: compare()
