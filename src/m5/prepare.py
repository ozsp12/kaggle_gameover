"""Read and validate training columns, prepare compact inputs for local runs."""
from pathlib import Path
import pandas as pd
import numpy as np
def load():
    p = Path('cache')
    p.mkdir(exist_ok=True)
    if not (p/'train.npy').is_file() or not (p/'ids.csv').is_file():
        raw = pd.read_csv('data/sales_train_evaluation.csv', dtype={f'd_{i}':np.int16 for i in range(1,1942)})
        assert raw.columns[5:].tolist()==[f'd_{i}' for i in range(1,1942)]
        raw.iloc[:,:5].to_csv(p/'ids.csv',index=False)
        np.save(p/'train.npy',raw.iloc[:,5:].to_numpy().copy(order='C'))
    ids = pd.read_csv(p/'ids.csv')
    y = np.load(p/'train.npy',mmap_mode='r')
    cal = pd.read_csv('data/calendar.csv',parse_dates=['date'])
    assert y.shape==(30490,1941) and not ids.duplicated(['item_id','store_id']).any()
    assert str(cal.date.iloc[1940].date())=='2016-05-22' and len(cal)==1969
    return ids,y,cal
if __name__=='__main__':
    ids,y,cal=load()
    print(ids.head(),y.shape,cal.date.iloc[[0,1940,1941,1968]].tolist())
    print(ids.groupby('store_id').size())
