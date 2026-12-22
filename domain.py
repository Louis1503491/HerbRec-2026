"""Latent prescription components learned from official training symptoms and herbs."""
import numpy as np

def normalize(rows):
    return rows / np.maximum(rows.sum(axis=1, keepdims=True), 1e-12)

def posterior(logits):
    return normalize(np.exp(logits - logits.max(axis=1, keepdims=True)))

class SparseCounts:
    """Multiply a binary incidence matrix by a dense matrix, including empty rows."""
    def __init__(self, rows):
        r, self.columns = np.nonzero(rows)
        counts = np.bincount(r, minlength=len(rows))
        self.present = np.flatnonzero(counts)
        self.starts = (np.cumsum(counts) - counts)[self.present]
        self.n = len(rows)

    def product(self, matrix):
        result = np.zeros((self.n, matrix.shape[1]), dtype=np.float32)
        result[self.present] = np.add.reduceat(matrix[self.columns], self.starts, axis=0)
        return result

def adapted_topic_scores(x, y, query, components=72, iterations=30, seed=59):
    # Each training row draws herbs and symptoms from one shared latent component.
    # At prediction time only the symptoms are observed.
    sx, sy = SparseCounts(x), SparseCounts(y)
    tx, ty = SparseCounts(x.T), SparseCounts(y.T)
    sp = normalize(x.sum(axis=0, keepdims=True) + .2).T
    hp = normalize(y.sum(axis=0, keepdims=True) + .2).T
    herb_count = y.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    index = rng.choice(len(x), components, replace=False)
    herb_dist = normalize(y[index] + 3*hp.T).T
    symptom_dist = normalize(x[index] + 3*sp.T).T
    prior = np.full(components, 1/components, dtype=np.float32)
    for step in range(iterations):
        evidence = sx.product(np.log(symptom_dist)) + .78*sy.product(np.log(herb_dist))
        resp = posterior(evidence + np.log(prior))
        mass = resp.sum(axis=0)
        prior = (mass + 1)/(len(x) + components)
        symptom_dist = normalize((tx.product(resp) + 9*sp).T).T
        herb_dist = normalize((ty.product(resp) + 16*hp).T).T
    utility = ty.product(resp*(12/(5+herb_count))).T / np.maximum(mass[:,None],1e-8)
    query_log = SparseCounts(query).product(np.log(symptom_dist))
    def refit(observed_log):
        adjusted = prior.copy()
        for _ in range(40):
            rate = posterior(np.log(adjusted) + observed_log).mean(axis=0)
            adjusted = (rate + .12 * prior) / 1.12
        return adjusted
    relative = np.clip(refit(query_log) / refit(sx.product(np.log(symptom_dist))), .25, 4)

    adapted = posterior(np.log(prior * relative) + query_log) @ utility
    return adapted



