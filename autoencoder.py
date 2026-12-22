"""Multitask prediction of held-out herbs from symptoms and partial prescriptions."""
import numpy as np


def _normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1.e-6)


def _expit(value):
    return 1/(1+np.exp(-np.clip(value,-24,24)))


def _basis(y, dim):
    # Initialize so commonly co-prescribed herbs have similar loadings, without
    # assuming missing labels are harder negatives than absent common herbs.
    rate = y.mean(0)
    standardized = (y-rate)/np.sqrt(.01+rate*(1-rate))
    cov = standardized.T @ standardized / len(y)
    spectrum, vectors = np.linalg.eigh(cov)
    proj = vectors[:,-dim:] * np.sqrt(np.maximum(spectrum[-dim:],0))[None,:]
    return _normalize(proj).astype(np.float32)


def _design(x, embeddings, known_count):
    length = x.sum(1,keepdims=True)
    norm = x / np.sqrt(length)
    attr = _normalize(embeddings-embeddings.mean(axis=0))
    eig,s,_=np.linalg.svd(attr,full_matrices=False)
    attr=_normalize(eig[:,:72]*(s[:72]**.7))
    return np.column_stack([norm,norm @ attr,(length==1)*norm*.45,np.log(length)]).astype(np.float32)


def train_arch(x,y,query,vectors,epochs=18,dim=80,seed=1305,save_points=(10,18)):
    # Keep a full score array at the boundary. Labels seen less than three times
    # are excluded from the neural objective; fallback is their empirical prior.
    known = y.sum(axis=0)>=3
    observation=y[:,known].copy()
    m=observation.shape[1]
    inputs = _design(np.concatenate([x,query]),vectors,len(x))
    train, test = inputs[:len(x)],inputs[len(x):]
    w=12/(5+y.sum(1,keepdims=True))
    prior=(w.T @ observation+.5)/(w.sum()+1)
    basis=_basis(observation,dim)
    rng=np.random.default_rng(seed)
    enc=rng.normal(0,.08,(train.shape[1],dim)).astype(np.float32)
    # Use related but untied herb encoder and classifier parameters.
    head=.9*basis.T.copy()
    herb_enc=1.2*basis.copy()
    bias=np.log(prior/(1-prior)).astype(np.float32)
    parameters=[enc,head,herb_enc,bias]
    avg=[np.zeros_like(p) for p in parameters]
    sq=[np.zeros_like(p) for p in parameters]
    step=0
    result={}
    for epoch in range(1,epochs+1):
        eta=.0025 if epoch<=13 else .0014
        order=rng.permutation(len(x))
        for offset in range(0,len(order),384):
            j=order[offset:offset+384]
            a=train[j]; b=observation[j]; weight=w[j]/len(j)
            sym=a @ enc
            pure=np.tanh(sym)
            primary=(_expit(pure@head+bias)-b)*weight
            # Auxiliary task masks all but a randomly selected group of herbs.
            visible = b*(rng.random(b.shape,dtype=np.float32)<.45)
            v=visible/np.sqrt(np.maximum(1,visible.sum(1,keepdims=True)))
            combo=np.tanh(.6*sym+v@herb_enc)
            auxiliary=.65*(_expit(combo@head+bias)-b)*(1-visible)*weight
            d1=(primary@head.T)*(1-pure*pure)
            d2=(auxiliary@head.T)*(1-combo*combo)
            gradients=[a.T@(d1+.6*d2)+.00055*enc,
                       pure.T@primary+combo.T@auxiliary+.0004*head,
                       v.T@d2+.0004*herb_enc,
                       (primary+auxiliary).sum(0,keepdims=True)]
            step+=1
            for param,grad,first,second in zip(parameters,gradients,avg,sq):
                first *= .9; first += .1*grad
                second *= .999; second += .001*grad*grad
                param -= eta/(1-.9**step)*first/(np.sqrt(second/(1-.999**step))+1e-8)
        if epoch in save_points or epoch==epochs:
            pred=np.tile(y.mean(axis=0),(len(query),1))
            pred[:,known]=_expit(np.tanh(test@enc)@head+bias)
            result[epoch]=pred
    return result


def predict(x,y,query,vectors):
    scores=train_arch(x,y,query,vectors)
    return .45*scores[10]+.55*scores[18]

