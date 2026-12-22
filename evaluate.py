"""Check the report on three held-out segments of the course training file."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np

from recommend import load_inputs, predict, ROOT
from generate import rank
from autoencoder import predict as predict_masked
from adapt import candidates

def scores_for_segment(x, y, q, vec, graph, target):
    base = predict(x, y, q, vec, graph)
    denoise = predict_masked(x, y, q, vec)
    changed = candidates(x, y, q, base)
    plus = changed["moment0.65"]
    style = changed["style0.65"]
    evidence = .80*base+.20*denoise
    evidence += .10*(plus-base)+.35*(style-base)
    log_e = np.log(np.maximum(evidence, 1e-12))
    log_freq = np.log(np.maximum(y.mean(0), 1e-4))
    with np.load(ROOT / "reference.npz") as f:
        strength = np.minimum(1, np.log1p(f["counts"])/np.log(5))
    text = q @ strength / np.sqrt(q.sum(axis=1, keepdims=True))
    def top(matrix):
        return np.argsort(-matrix,axis=1,kind="stable")[:, :5]
    pred = {
        'popular': np.broadcast_to(top(y.sum(0,keepdims=True)),(len(q),5)),
        'base': top(base),
        'no_mask_model':rank(y,q,base,base,plus,style),
        'no_moment_style':rank(y,q,base,denoise,base,base),
        'no_text':top(log_e - .10*log_freq),
        'no_frequency':top(log_e + .35*text),
        'full':rank(y,q,base,denoise,plus,style),
    }
    assert np.array_equal(pred["full"], top(log_e-.10*log_freq+.35*text))
    def score(items):
        hits = np.take_along_axis(target,items,axis=1).sum(1,dtype="int64")
        return 2*hits/(5+target.sum(1,dtype="int64"))
    result = {key:score(items) for key,items in pred.items()}
    single=q.sum(1)==1
    result['single_base']=result['base'][single]
    result['multi_base']=result['base'][~single]
    result['single_full']=result['full'][single]
    result['multi_full']=result['full'][~single]
    # Compare whole symptom sets, not the order in which symptoms were recorded.
    def keys(matrix):
        return [v.tobytes() for v in np.packbits(matrix.astype(bool),axis=1)]
    patterns = set(keys(x))
    seen = np.array([v in patterns for v in keys(q)])
    for category, mask in [('seen',seen),('unseen',~seen),
                           ('multi_seen',~single & seen),('multi_unseen',~single & ~seen)]:
        for variant in ('base','no_text','full'):
            result[category+'_'+variant] = result[variant][mask]
    # A change in the order of the same five herbs cannot change F1@5.
    replaced = np.any(np.sort(pred['no_text'],1)!=np.sort(pred['full'],1),axis=1)
    delta = result['full'] - result['no_text']
    assert np.all(delta[~replaced]==0)
    result['text_replaced'] = replaced
    result['text_better'] = delta > 0
    result['text_worse'] = delta < 0
    result['text_equal_after_replacement'] = replaced & (delta==0)
    result['text_order_only'] = (~replaced) & (pred['no_text']!=pred['full']).any(1)
    return result

def main():
    x,y,_,_,v,g = load_inputs()
    results=[]
    for stop,end in ((14000,18500),(18500,23000),(23000,len(x))):
        out=scores_for_segment(x[:stop],y[:stop],x[stop:end],v,g,y[stop:end])
        results.append(out)
        print(stop,end,{k:round(float(a.mean()),8) for k,a in out.items()},flush=True)
    for key in results[0]:
        a=np.concatenate([r[key] for r in results])
        if key.startswith('text_'):
            print(key, int(a.sum()), 'out of', len(a), flush=True)
        else:
            print(key, len(a), float(a.mean()), flush=True)

if __name__ == '__main__':
    main()

