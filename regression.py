from collections import Counter
from itertools import combinations

import numpy as np


def regression_scores(x, y, query):
    # Repeated identical herb sets receive a square-root frequency discount.
    packed = np.packbits(y.astype(bool),axis=1)
    _, inverse, counts = np.unique(packed,axis=0,return_inverse=True,return_counts=True)
    weights = np.sqrt((1/counts[inverse]).astype(np.float32))
    weights /= weights.mean()
    pairs = Counter(p for row in x for p in combinations(np.flatnonzero(row),2))
    kept = [p for p,n in pairs.most_common(500) if n >= 8]

    def design(binary):
        length = binary.sum(axis=1,keepdims=True)
        features = [np.ones(len(binary),np.float32),binary/np.sqrt(length),
                    (length==1)*binary*.45,(length==2)*binary*.24]
        if kept:
            i,j = np.asarray(kept).T
            features.append((binary[:,i]*binary[:,j])*.7)
        features.append(np.minimum(length,6)*.2)
        return np.column_stack(features)

    train = design(x)
    target = y*(12/(5+y.sum(axis=1,keepdims=True)))
    weighted = train*weights[:,None]
    gram = weighted.T @ train
    gram.flat[::len(gram)+1] += 8
    gram[0,0] -= 8
    prediction = design(query) @ np.linalg.solve(gram,weighted.T @ target)

    patterns, inv = np.unique(np.packbits(x.astype(bool),axis=1),
                              axis=0,return_inverse=True)
    lookup = {row.tobytes():i for i,row in enumerate(patterns)}
    mass = np.r_[np.bincount(inv,weights),0].astype(np.float32)
    sums = np.zeros((len(mass),y.shape[1]),np.float32)
    np.add.at(sums,inv,target*weights[:,None])
    keys = [lookup.get(r.tobytes(),len(patterns)) for r in np.packbits(query.astype(bool),axis=1)]
    smoothed = (sums[keys]+15*prediction)/(mass[keys,None]+15)
    return .7*prediction+.3*smoothed

