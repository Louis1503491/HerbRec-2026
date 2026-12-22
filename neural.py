"""Reduced-rank logistic model fitted to symptoms and prescription labels."""
import numpy as np


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -25, 25)))


def design(binary, semantic):
    count = binary.sum(axis=1, keepdims=True)
    scaled = binary / np.sqrt(count)
    return np.column_stack([scaled, scaled @ semantic, np.log(count)]).astype(np.float32)


def semantic_model(x, y, query, embeddings, seed=150):
    rng = np.random.default_rng(seed)
    emb = embeddings.astype(np.float32)
    emb = emb - emb.mean(axis=0)
    u, s, _ = np.linalg.svd(emb, full_matrices=False)
    semantic = u[:, :64] * s[:64]
    semantic /= max(np.mean(np.linalg.norm(semantic,axis=1)), 1e-6)
    train = design(x, semantic)
    test = design(query, semantic)
    # Importance-weighted Bernoulli loss estimates per-herb expected F1 gain up to a row constant.
    weights = 12 / (5 + y.sum(axis=1, keepdims=True))
    herb_prior = (weights.T @ y + 0.4) / (weights.sum()+1)
    a = rng.normal(0, .10, (train.shape[1], 96)).astype(np.float32)
    b = rng.normal(0, .055, (96, y.shape[1])).astype(np.float32)
    bias = np.log(herb_prior / (1-herb_prior)).astype(np.float32)
    params = (a, b, bias)
    moment = [np.zeros_like(p) for p in params]
    velocity = [np.zeros_like(p) for p in params]
    step = 0

    for epoch in range(1,17):
        order = rng.permutation(len(x))
        rate = .003
        for lo in range(0,len(order),384):
            ids = order[lo:lo+384]
            inputs = train[ids]
            hidden = np.tanh(inputs @ a)
            probs = sigmoid(hidden @ b + bias)
            residual = (probs-y[ids]) * weights[ids] / len(ids)
            gradients = (inputs.T @ ((residual @ b.T)*(1-hidden**2)) + .0007*a,
                         hidden.T @ residual + .0006*b, residual.sum(axis=0,keepdims=True))
            step += 1
            for p,g,m,v in zip(params,gradients,moment,velocity):
                m *= .9
                m += .1*g
                v *= .999
                v += .001*g*g
                p -= rate*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        if epoch == 16:
            return sigmoid(np.tanh(test @ a) @ b + bias)



