import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import faiss
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from xgboost import XGBClassifier

from memberai.retrieval import Catalog


def read_rows(path):
    with path.open(encoding="latin-1") as stream:
        return [line.rstrip("\n").split("::") for line in stream]


def split(rows):
    rows.sort(key=lambda row: row[3])
    cutoffs = [rows[int(len(rows) * f)][3] for f in (0.8, 0.9)]
    a, b = (next(i for i, row in enumerate(rows) if row[3] == t) for t in cutoffs)
    return rows[:a], rows[a:b], rows[b:]


class TwoTower(nn.Module):
    def __init__(self, users, items):
        super().__init__()
        self.user = nn.Sequential(nn.Embedding(users, 48), nn.Linear(48, 48))
        self.item = nn.Sequential(nn.Embedding(items, 48), nn.Linear(48, 48))


def fit_tower(data, users, items, epochs, device):
    model = TwoTower(len(users), len(items)).to(device)
    positive = [(users[u], items[i]) for u, i, rating, _ in data if rating >= 4]
    pairs = torch.tensor(positive, dtype=torch.long)
    known = torch.zeros((len(users), len(items)), dtype=torch.bool)
    known[pairs[:, 0], pairs[:, 1]] = True
    known = known.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for epoch in range(epochs):
        for batch in torch.randperm(len(pairs)).split(512):
            users_in_batch, items_in_batch = pairs[batch].to(device).T
            left = F.normalize(model.user(users_in_batch))
            right = F.normalize(model.item(items_in_batch))
            logits = (left @ right.T) / 0.12
            mask = known[users_in_batch[:, None], items_in_batch[None, :]]
            mask.fill_diagonal_(False)
            loss = F.cross_entropy(logits.masked_fill(mask, -torch.inf),
                                   torch.arange(len(batch), device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}: last batch loss={loss.item():.4f}", flush=True)
    with torch.no_grad():
        return tuple(F.normalize(tower(torch.arange(size, device=device))).cpu().numpy()
                     for tower, size in ((model.user, len(users)), (model.item, len(items))))


def targets(rows, catalog, item_indices):
    relevant = defaultdict(set)
    for user, item, rating, _ in rows:
        item_idx = item_indices.get(item)
        if rating >= 4 and item_idx is not None and item_idx not in catalog.history.get(user, ()):
            relevant[user].add(item_idx)
    return relevant


def measure(hits, relevant):
    recall = sum(hits) / len(relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(relevant))))
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    return recall, dcg / ideal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ml-1m"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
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
    user_vecs, item_vecs = fit_tower(base, users, items, args.epochs, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "users.npy", user_vecs)
    index = faiss.IndexFlatIP(item_vecs.shape[1])
    index.add(item_vecs)
    faiss.write_index(index, str(args.output / "items.faiss"))
    (args.output / "catalog.json").write_text(json.dumps(dict(
        users=users, movies=movies, history={k: sorted(v) for k, v in history.items()},
        popularity=popularity.tolist())))
    catalog = Catalog(args.output, load_ranker=False)
    matrices, labels = [], []
    for user, relevant in targets(validation, catalog, items).items():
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
    cohort = targets(test, catalog, items)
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
