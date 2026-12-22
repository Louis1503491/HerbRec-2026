"""Estimate changes in the distribution of prescription labels from marginal symptoms."""
import numpy as np


def standardize(vectors, floor):
    centered = vectors-vectors.mean(axis=0)
    return centered/np.maximum(np.std(centered,axis=0), floor)


def domain_features(x):
    n=x.sum(axis=1,keepdims=True)
    return np.column_stack([x/np.sqrt(n), (n==1), (n>=3), (n>=5)]).astype(np.float32)


def label_features(y):
    n=y.sum(axis=1,keepdims=True)
    h=y/np.sqrt(n)
    return np.column_stack([h,np.log(n)])


def moment_weights(x,y,query):
    # Predict standardized symptom moments from herb sets, then balance their
    # expectations against the observed target symptoms. Truncation and L2
    # shrinkage limit extrapolation in weakly identified directions.
    sx=domain_features(x);sq=domain_features(query)
    mean=sx.mean(0)
    scale=np.maximum(sx.std(0),.045)
    sx=(sx-mean)/scale
    change=np.clip((sq.mean(0)-mean)/scale,-.45,.45)
    h=standardize(label_features(y), .032)
    norm=len(x)
    hh=h.T@h/norm
    hh.flat[::len(hh)+1]+=.7
    hx=h.T@sx/norm
    predicted=h@np.linalg.solve(hh,hx)
    second=predicted.T@predicted/norm
    second.flat[::len(second)+1]+=.06
    log_w=predicted@np.linalg.solve(second,change)
    return np.exp(np.clip(log_w,-2.0,2.0))


def style_weights(x,y,q):
    # Infer an herb-set proxy for target-style symptoms from auxiliary
    # domain-classification features, with separate regularization.
    f=domain_features(x)
    t=domain_features(q)
    delta=np.log((t.mean(0)+.0006)/(f.mean(0)+.0006))
    d=f@delta / np.sqrt(np.maximum(x.sum(1),1))
    h=standardize(label_features(y),.03)
    gram=h.T@h/len(h)
    gram.flat[::len(gram)+1]+=.30
    score=h@np.linalg.solve(gram,h.T@(d-d.mean())/len(h))
    return np.exp(np.clip(3*score,-2.0,2.0))


def smooth_scores(x,y,q,weights):
    n=x.sum(1,keepdims=True);qn=q.sum(1,keepdims=True)
    def design(x,n):
        return np.column_stack([np.ones(len(x),np.float32),x/np.sqrt(n),x*(n==1)*.45,np.log(n)*.5])
    a,b=design(x,n),design(q,qn)
    weights=weights/np.mean(weights)
    gram=(a.T*weights)@a;gram.flat[::len(gram)+1]+=9;gram[0,0]-=9
    return b@np.linalg.solve(gram,(a.T*weights)@y)


def candidates(x,y,q,v3):
    out={}
    utility=y*(12/(5+y.sum(1,keepdims=True)))
    unweighted=smooth_scores(x,utility,q,np.ones(len(x),dtype=np.float32))
    for name,w in [('moment',moment_weights(x,y,q)),('style',style_weights(x,y,q))]:
        weighted=smooth_scores(x,utility,q,w)
        adjustment=weighted-unweighted
        for factor in (.30,.65,1.0):
            out[name+str(factor)]=v3+factor*adjustment
        herb_ratio=np.average(utility,weights=w,axis=0)/np.maximum(utility.mean(0),.0005)
        out[name+'prior']=v3*np.clip(herb_ratio,.55,1.8)**.5
    return out

