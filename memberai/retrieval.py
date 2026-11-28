import json
from pathlib import Path

import faiss
import numpy as np
import xgboost as xgb


def features(similarity, popularity, genre_match):
    return np.column_stack((similarity, popularity, genre_match)).astype("float32")


class Catalog:
    def __init__(self, directory: Path, load_ranker=True):
        meta = json.loads((directory / "catalog.json").read_text())
        self.movies = meta["movies"]
        self.history = {int(k): set(v) for k, v in meta["history"].items()}
        self.users = {int(k): v for k, v in meta["users"].items()}
        self.vectors = np.load(directory / "users.npy", allow_pickle=False)
        self.popularity = np.asarray(meta["popularity"], dtype="float32")
        self.pop_order = np.argsort(-self.popularity, kind="stable")
        self.index = faiss.read_index(str(directory / "items.faiss"))
        self.ranker = None
        if load_ranker:
            self.ranker = xgb.XGBClassifier(n_jobs=1)
            self.ranker.load_model(directory / "ranker.json")

    def candidates(self, user, genre="", limit=100):
        seen = self.history.get(user, set())
        count = min(len(self.movies), limit + len(seen))
        if user in self.users:
            scores, ids = self.index.search(self.vectors[[self.users[user]]], count)
            pairs = zip(ids[0], scores[0])
        else:
            pairs = ((i, 0.0) for i in self.pop_order[:count])
        eligible = [(i, s) for i, s in pairs if i not in seen][:limit]
        ids = np.asarray([i for i, _ in eligible], dtype=int)
        match = [genre in self.movies[i]["genres"] for i in ids]
        return ids, features([s for _, s in eligible], self.popularity[ids], match)

    def recommend(self, user, genre, k):
        ids, matrix = self.candidates(user, genre)
        if not len(ids):
            return []
        scores = self.ranker.predict_proba(matrix)[:, 1]
        order = np.argsort(-scores, kind="stable")[:k]
        return [dict(self.movies[ids[i]], score=float(scores[i])) for i in order]
