"""Recreate report statistics. A reference file is used only for retrospective scoring."""
from pathlib import Path
import argparse
import json
import numpy as np
from recommend import load_inputs, rows, ROOT
from metrics import f1_at_5

def read_sets(p):
    records=rows(p)
    output={int(r['user_id']):json.loads(r['item_ids']) for r in records}
    assert len(output)==len(records)
    return output

def describe(args):
    x,y,q,ids,_,_=load_inputs()
    print('Interactions',int(y.sum()),'Unseen symptoms and herbs',int((x.sum(0)==0).sum()),int((y.sum(0)==0).sum()))
    for a in (x,q):
        print('Records, single, distinct sets',len(a),int((a.sum(1)==1).sum()),len(np.unique(np.packbits(a.astype(bool),axis=1),axis=0)))
    cough=next(int(r['symptom_id']) for r in rows(ROOT/'data/symptoms.csv') if r['symptom_name']=='咳嗽')
    y_cough=y[(x[:,cough]==1)&(x.sum(1)==1)]
    print('Cough only, distinct herb sets',len(y_cough),len(np.unique(np.packbits(y_cough.astype(bool),axis=1),axis=0)))
    print('Training mean and median prescription size', y.sum(1,dtype=int).mean(), np.median(y.sum(1)))
    # One fixed list per identical input, for descriptive analysis of the training data only.
    names={int(r['item_id']):r['herb_name'] for r in rows(ROOT/'data/items.csv')}
    a=y_cough.astype(float)
    counts=a.sum(0)
    gains=(2*a/(5+a.sum(1,keepdims=True))).mean(0)
    raw=np.argsort(-counts,kind='stable')
    weighted=np.argsort(-gains,kind='stable')
    print('Herb, count, mean contribution, rank by count, rank by contribution')
    for j in raw[:6]:
        print(names[j],int(counts[j]),round(gains[j],8),int(np.where(raw==j)[0][0])+1,
              int(np.where(weighted==j)[0][0])+1)
    print('Training example only, raw and weighted lists',gains[raw[:5]].sum(),gains[weighted[:5]].sum())
    if args.reference:
        truth=read_sets(args.reference)
        assert set(ids)==set(truth)
        all_scores=[]
        for file in args.predictions:
            p=read_sets(file)
            scores=np.array([2*len(set(p[u])&set(truth[u]))/(5+len(set(truth[u]))) for u in ids])
            single=q.sum(1)==1
            print(file.name,'all, single, multiple',f1_at_5(p,truth), scores[single].mean(),scores[~single].mean())
            all_scores.append(scores)
        if len(all_scores)==2:
            a,b=all_scores
            print('Second vs first, better / tied / worse',int((b>a).sum()),int((b==a).sum()),int((b<a).sum()))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--reference',type=Path)
    ap.add_argument('predictions',type=Path,nargs='*')
    describe(ap.parse_args())

