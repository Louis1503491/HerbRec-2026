"""Read the course data and train the base models."""
import csv
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '2'
import numpy as np

from neural import semantic_model
from domain import adapted_topic_scores
from regression import regression_scores
from knowledge import associations, support

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream,strict=True))


def names(path, id_field, name_field):
    records = sorted(rows(path), key=lambda r:int(r[id_field]))
    assert [int(r[id_field]) for r in records] == list(range(len(records)))
    return [r[name_field] for r in records]


def load_inputs():
    folder = ROOT/'data'
    symptoms = names(folder/'symptoms.csv','symptom_id','symptom_name')
    herbs = names(folder/'items.csv','item_id','herb_name')
    features = {int(r['user_id']):json.loads(r['symptom_ids']) for r in rows(folder/'user_features.csv')}
    labels = {}
    for row in rows(folder/'train_interactions.csv'):
        labels.setdefault(int(row['user_id']),set()).add(int(row['item_id']))
    train_ids = sorted(labels)
    test = rows(folder/'test.csv')
    test_ids = [int(r['user_id']) for r in test]
    assert len(test_ids)==len(set(test_ids)) and set(test_ids).isdisjoint(train_ids)
    assert all(json.loads(r['symptom_ids'])==features[int(r['user_id'])] for r in test)

    def encode(table, ids, width):
        matrix = np.zeros((len(ids),width),np.float32)
        for i,u in enumerate(ids):
            indices = list(table[u])
            assert indices and len(set(indices))==len(indices)
            assert all(0<=j<width for j in indices)
            matrix[i, indices] = 1
        return matrix

    x = encode(features,train_ids,len(symptoms))
    y = encode(labels,train_ids,len(herbs))
    query = encode(features,test_ids,len(symptoms))
    with np.load(ROOT/'symptom_bge.npz',allow_pickle=False) as emb:
        assert emb['symptom_names'].tolist()==symptoms
        assert emb['symptom_ids'].tolist()==list(range(len(symptoms)))
        vectors = emb['vectors']
    graph = associations(ROOT/'mesh.txt',symptoms,herbs)
    return x,y,query,test_ids,vectors,graph


def predict(x,y,query,vectors,graph):
    semantic = semantic_model(x,y,query,vectors)
    regression = regression_scores(x,y,query)
    topics = adapted_topic_scores(x,y,query)
    score = .45*semantic+.35*regression+.20*topics
    rare = (query @ (x.sum(axis=0)<80).astype(np.float32))>0
    return score*(1+.25*rare[:,None]*support(x,query,graph))
