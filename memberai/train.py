import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import faiss
import numpy as np
import torch
from xgboost import XGBClassifier

from memberai.retrieval import Catalog
from pipelines.train_two_tower import fit_tower


def read_rows(path):
    with path.open(encoding="latin-1") as stream:
        return [line.rstrip("\n").split("::") for line in stream]


def split(rows):
    rows.sort(key=lambda row: row[3])
    cutoffs = [rows[int(len(rows) * f)][3] for f in (0.8, 0.9)]
    a, b = (next(i for i, row in enumerate(rows) if row[3] == t) for t in cutoffs)
    return rows[:a], rows[a:b], rows[b:]


def targets(rows, history, item_indices):
    relevant = defaultdict(set)
    for user, item, rating, _ in rows:
        item_idx = item_indices.get(item)
        if rating >= 4 and item_idx is not None and item_idx not in history.get(user, ()):
            relevant[user].add(item_idx)
    return relevant


def measure(hits, relevant):
    recall = sum(hits) / len(relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(relevant))))
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    return recall, dcg / ideal


def evaluate_retrieval(user_vectors, item_vectors, users, history, relevant, popularity):
    index = faiss.IndexFlatIP(item_vectors.shape[1])
    index.add(item_vectors)
    popular = np.argsort(-popularity, kind="stable")
    results = []
    for user, targets_for_user in relevant.items():
        seen = history.get(user, ())
        if user in users:
            count = min(index.ntotal, 20 + len(seen))
            _, indices = index.search(user_vectors[[users[user]]], count)
            candidates = indices[0]
        else:
            candidates = popular
        top = [item for item in candidates if item not in seen][:20]
        hits = [item in targets_for_user for item in top]
        recall = sum(hits) / len(targets_for_user)
        _, ndcg = measure(hits[:10], targets_for_user)
        results.append((recall, ndcg))
    return tuple(map(float, np.mean(results, axis=0)))


def main(retrieval_only=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/retrieval-only" if retrieval_only else "artifacts"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("PyTorch MPS is unavailable on this host")
    print(f"Device: {args.device} | MPS available: {torch.backends.mps.is_available()}", flush=True)
    start = time.perf_counter()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(1)
    base, validation, test = split([tuple(map(int, row)) for row in read_rows(args.data / "ratings.dat")])
    liked = [row for row in base if row[2] >= 4]
    users = {value: i for i, value in enumerate(sorted({row[0] for row in liked}))}
    items = {value: i for i, value in enumerate(sorted({row[1] for row in liked}))}
    metadata = {int(i): dict(item_id=int(i), title=title, genres=genres.split("|"))
                for i, title, genres in read_rows(args.data / "movies.dat")}
    movies = [metadata[item] for item in items]
    history = defaultdict(set)
    for u, i, _, _ in base:
        if i in items:
            history[u].add(items[i])
    popularity = np.log1p(np.bincount([items[row[1]] for row in liked], minlength=len(items)))
    validation_targets = targets(validation, history, items)

    def evaluate(user_vectors, item_vectors):
        return evaluate_retrieval(user_vectors, item_vectors, users, history, validation_targets, popularity)

    user_vecs, item_vecs, epoch_metrics = fit_tower(base, users, items, args.epochs, args.device, evaluate)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "users.npy", user_vecs)
    index = faiss.IndexFlatIP(item_vecs.shape[1])
    index.add(item_vecs)
    faiss.write_index(index, str(args.output / "items.faiss"))
    (args.output / "catalog.json").write_text(json.dumps(dict(
        users=users, movies=movies, history={k: sorted(v) for k, v in history.items()},
        popularity=popularity.tolist())))
    (args.output / "retrieval_epochs.json").write_text(json.dumps({
        "device": args.device,
        "mps_available": torch.backends.mps.is_available(),
        "cohort": "validation",
        "validation_users": len(validation_targets),
        "epochs": epoch_metrics,
    }, indent=2) + "\n")
    if retrieval_only:
        return
    catalog = Catalog(args.output, load_ranker=False)
    matrices, labels = [], []
    for user, relevant in targets(validation, catalog.history, items).items():
        ids, matrix = catalog.candidates(user)
        # Simulate a session preference from previously observed training interactions.
        prior = sorted(catalog.history.get(user, ()))
        if prior:
            genre = movies[prior[user % len(prior)]]["genres"][0]
            matched = matrix.copy()
            matched[:, 2] = [genre in movies[i]["genres"] for i in ids]
            matrices.append(matched)
            labels.extend(int(i in relevant) for i in ids)
        matrices.append(matrix)
        labels.extend(int(i in relevant) for i in ids)
    ranker = XGBClassifier(n_estimators=80, max_depth=4, n_jobs=2, random_state=42)
    ranker.fit(np.concatenate(matrices), labels)
    ranker.save_model(args.output / "ranker.json")
    catalog.ranker = ranker
    results = defaultdict(list)
    cohort = targets(test, catalog.history, items)
    for user, relevant in cohort.items():
        ids, matrix = catalog.candidates(user)
        ranked = ids[np.argsort(-ranker.predict_proba(matrix)[:, 1], kind="stable")][:10]
        popular = [i for i in catalog.pop_order if i not in catalog.history.get(user, ())][:10]
        for name, ranking in (("popularity", popular), ("retrieval", ids[:10]), ("ranker", ranked)):
            results[name].append(measure([i in relevant for i in ranking], relevant))
    report = dict(device=args.device, epochs=args.epochs, split_sizes=list(map(len, (base, validation, test))),
                  test_users=len(cohort), test_known_unseen_positives=sum(map(len, cohort.values())),
                  seconds=round(time.perf_counter()-start, 2),
                  metrics={k: dict(zip(("recall_at_10", "ndcg_at_10"), np.mean(v, axis=0)))
                           for k, v in results.items()})
    output = json.dumps(report, indent=2)
    (args.output / "offline.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
