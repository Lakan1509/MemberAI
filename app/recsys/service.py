from pathlib import Path
from typing import Protocol

import faiss

from memberai.retrieval import Catalog


class RecSysBackend(Protocol):
    def recommend(self, user: int, genre: str, k: int) -> list[dict]: ...


class TwoStageRecSysService(Catalog):
    def __init__(self, artifact_dir: str | Path = "artifacts"):
        super().__init__(Path(artifact_dir), population_embedding=True)


def rank(catalog: RecSysBackend, user: int, genre: str):
    # FAISS applies this limit to the invoking worker thread.
    faiss.omp_set_num_threads(1)
    return catalog.recommend(user, genre, 20)
