from collections import Counter
import json
from pathlib import Path

import faiss
import numpy as np
import xgboost as xgb


def features(similarity, popularity, genre_match):
    return np.column_stack((similarity, popularity, genre_match)).astype("float32")


class Catalog:
    def __init__(self, directory: Path, load_ranker=True, *, population_embedding=False):
        meta = json.loads((directory / "catalog.json").read_text())
        self.movies = meta["movies"]
        self.history = {int(k): set(v) for k, v in meta["history"].items()}
        self.users = {int(k): v for k, v in meta["users"].items()}
        self.vectors = np.load(directory / "users.npy", allow_pickle=False)
        self.population_vector = None
        if population_embedding and len(self.vectors):
            mean = self.vectors.mean(axis=0, keepdims=True)
            norm = np.linalg.norm(mean)
            if norm > 1e-8:
                self.population_vector = (mean / norm).astype("float32")
        self.popularity = np.asarray(meta["popularity"], dtype="float32")
        self.pop_order = np.argsort(-self.popularity, kind="stable")
        self.index = faiss.read_index(str(directory / "items.faiss"))
        self.activity = {user: np.log1p(len(items)) for user, items in self.history.items()}
        self.genre_affinity = {}
        for user, items in self.history.items():
            counts = Counter(genre for item in items for genre in self.movies[item]["genres"])
            total = sum(counts.values())
            self.genre_affinity[user] = {genre: count / total for genre, count in counts.items()}
        self.ranker = None
        if load_ranker:
            self.ranker = xgb.XGBClassifier(n_jobs=1)
            self.ranker.load_model(directory / "ranker.json")

    def candidates(self, user, genre="", limit=100):
        seen = self.history.get(user, set())
        count = min(len(self.movies), limit + len(seen))
        vector = self.vectors[[self.users[user]]] if user in self.users else self.population_vector
        if vector is not None:
            scores, ids = self.index.search(vector, count)
            pairs = zip(ids[0], scores[0])
        else:
            pairs = ((i, 0.0) for i in self.pop_order[:count])
        eligible = [(i, s) for i, s in pairs if i not in seen][:limit]
        ids = np.asarray([i for i, _ in eligible], dtype=int)
        match = [genre in self.movies[i]["genres"] for i in ids]
        return ids, features([s for _, s in eligible], self.popularity[ids], match)

    def ranker_features(self, user, ids, base_features):
        affinity = self.genre_affinity.get(user, {})
        genres = [self.movies[i]["genres"] for i in ids]
        return np.column_stack((
            base_features[:, 0],
            np.full(len(ids), self.activity.get(user, 0.0)),
            base_features[:, 1],
            [sum(affinity.get(genre, 0.0) for genre in item_genres) for item_genres in genres],
            [len(item_genres) for item_genres in genres],
            base_features[:, 2],
        )).astype("float32")

    def recommend(self, user, genre, k):
        ids, matrix = self.candidates(user, genre)
        if not len(ids):
            return []
        if self.ranker.n_features_in_ != matrix.shape[1]:
            matrix = self.ranker_features(user, ids, matrix)
        scores = self.ranker.predict_proba(matrix)[:, 1]
        order = np.argsort(-scores, kind="stable")[:k]
        return [dict(self.movies[ids[i]], score=float(scores[i])) for i in order]
