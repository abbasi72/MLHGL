def build_similarity_hypergraph(drug_features, k=5):
    nbrs = NearestNeighbors(n_neighbors=k).fit(drug_features)
    _, indices = nbrs.kneighbors(drug_features)
    return [list(idx) for idx in indices]