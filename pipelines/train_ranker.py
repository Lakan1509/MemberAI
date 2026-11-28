"""Fit and evaluate the stage-two model using a completed Stage-1 bundle."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import faiss
import numpy as np
from xgboost import XGBClassifier

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memberai.retrieval import Catalog


def fit_and_evaluate(directory, validation, test):
    from memberai.train import measure, targets

    faiss.omp_set_num_threads(1)
    catalog = Catalog(directory, load_ranker=False)
    items = {movie["item_id"]: i for i, movie in enumerate(catalog.movies)}
    matrices, labels = [], []
    for user, relevant in targets(validation, catalog.history, items).items():
        ids, matrix = catalog.candidates(user)
        # Simulate a session preference from previously observed training interactions.
        prior = sorted(catalog.history.get(user, ()))
        if prior:
            genre = catalog.movies[prior[user % len(prior)]]["genres"][0]
            matched = matrix.copy()
            matched[:, 2] = [genre in catalog.movies[i]["genres"] for i in ids]
            matrices.append(catalog.ranker_features(user, ids, matched))
            labels.extend(int(i in relevant) for i in ids)
        matrices.append(catalog.ranker_features(user, ids, matrix))
        labels.extend(int(i in relevant) for i in ids)
    ranker = XGBClassifier(n_estimators=80, max_depth=4, n_jobs=2, random_state=42)
    if len(set(labels)) < 2:
        raise ValueError("FAISS validation candidates must include both positive and negative labels")
    ranker.fit(np.concatenate(matrices), labels)
    ranker.save_model(directory / "ranker.json")
    catalog.ranker = ranker
    results = defaultdict(list)
    cohort = targets(test, catalog.history, items)
    for user, relevant in cohort.items():
        ids, matrix = catalog.candidates(user)
        scores = ranker.predict_proba(catalog.ranker_features(user, ids, matrix))[:, 1] if len(ids) else []
        ranked = ids[np.argsort(-np.asarray(scores), kind="stable")][:10]
        popular = [i for i in catalog.pop_order if i not in catalog.history.get(user, ())][:10]
        for name, ranking in (("popularity", popular), ("retrieval", ids[:10]), ("ranker", ranked)):
            results[name].append(measure([i in relevant for i in ranking], relevant))
    metrics = {name: dict(zip(("recall_at_10", "ndcg_at_10"), np.mean(values, axis=0)))
               for name, values in results.items()}
    lift = metrics["ranker"]["ndcg_at_10"] - metrics["retrieval"]["ndcg_at_10"]
    print(f"Stage-1 NDCG@10: {metrics['retrieval']['ndcg_at_10']:.6f} | "
          f"Stage-2 NDCG@10: {metrics['ranker']['ndcg_at_10']:.6f} | lift: {lift:+.6f}")
    return dict(test_users=len(cohort), test_known_unseen_positives=sum(map(len, cohort.values())),
                ndcg_at_10_lift=lift, metrics=metrics)


def main():
    from memberai.train import read_rows, split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    required = ("catalog.json", "items.faiss", "users.npy")
    if not all((args.artifacts / name).is_file() for name in required):
        parser.error("Stage-1 artifacts are missing. Run the two-tower trainer or pass --artifacts.")
    base, validation, test = split([tuple(map(int, row)) for row in read_rows(args.data / "ratings.dat")])
    result = fit_and_evaluate(args.artifacts, validation, test)
    result["split_sizes"] = list(map(len, (base, validation, test)))
    (args.artifacts / "ranker_evaluation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
