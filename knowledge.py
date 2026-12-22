from pathlib import Path
import numpy as np


def associations(text_path, symptoms, herbs):
    symptom_index = {name:i for i, name in enumerate(symptoms)}
    herb_index = {name:i for i, name in enumerate(herbs)}
    graph = np.zeros((len(symptoms),len(herbs)), np.float32)
    for line in Path(text_path).read_text(encoding='utf-8-sig').splitlines():
        tokens = line.split()
        if tokens and tokens[0] in symptom_index:
            for herb in tokens[1:]:
                if herb in herb_index:
                    graph[symptom_index[tokens[0]],herb_index[herb]] = 1
    return graph


def support(x, query, graph):
    # The prior contributes more for symptoms with fewer observed training examples.
    reliability = np.sqrt(80/(80+x.sum(axis=0)))
    return np.minimum(1, ((query * reliability) @ graph) / np.sqrt(query.sum(axis=1,keepdims=True)))

