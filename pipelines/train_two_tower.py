"""Train the two-tower retriever and export its FAISS index."""

import torch
from torch import nn
from torch.nn import functional as F


class TwoTower(nn.Module):
    def __init__(self, users, items):
        super().__init__()
        self.user = nn.Sequential(nn.Embedding(users, 48), nn.Linear(48, 48))
        self.item = nn.Sequential(nn.Embedding(items, 48), nn.Linear(48, 48))


def fit_tower(data, users, items, epochs, device, evaluate):
    model = TwoTower(len(users), len(items)).to(device)
    positive = [(users[u], items[i]) for u, i, rating, _ in data if rating >= 4]
    pairs = torch.tensor(positive, dtype=torch.long)
    known = torch.zeros((len(users), len(items)), dtype=torch.bool)
    known[pairs[:, 0], pairs[:, 1]] = True
    known = known.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    def export_vectors():
        with torch.no_grad():
            return tuple(F.normalize(tower(torch.arange(size, device=device))).cpu().numpy()
                         for tower, size in ((model.user, len(users)), (model.item, len(items))))

    history = []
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
        user_vectors, item_vectors = export_vectors()
        recall, ndcg = evaluate(user_vectors, item_vectors)
        history.append({"epoch": epoch + 1, "recall_at_20": recall, "ndcg_at_10": ndcg})
        print(f"Epoch {epoch + 1:02d} | Recall@20: {recall:.6f} | NDCG@10: {ndcg:.6f}", flush=True)
    return user_vectors, item_vectors, history


if __name__ == "__main__":
    from memberai.train import main

    main(retrieval_only=True)
