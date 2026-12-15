"""Fit an action forecast compatible with forecast.encoded's variable-width ReLU model."""
from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LABELS = ("other", "pass", "drive", "screen", "shot")
FEATURES, CLASSES = 93, len(LABELS)
BRANCHES = (
    (96, 48, .03, .12, .030),
    (128, 64, .22, .18, .025),
    (80, 48, .40, .15, .040),
)


def arrays(features, labels):
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels).reshape(-1)
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] not in (93,150) or len(y) == 0:
        raise ValueError("Expected nonempty (N, 93 or 150) features and N labels")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Training and validation arrays must be finite")
    if np.any((y < 0) | (y >= CLASSES) | (y != y.astype(np.int64))):
        raise ValueError("Expected integer READ action IDs 0 through 4")
    return x, y.astype(np.int64)


def fit_branch(x, y, vx, vy, prior, settings, seed):
    h1, h2, balance, dropout, decay = settings
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[1], h1), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(dropout / 2),
        nn.Linear(h2, CLASSES),
    )
    weights = prior.pow(-balance)
    weights /= (weights * prior).sum()
    correction = weights.log()
    valid_weight = prior[vy].pow(-.17)
    n = len(y)
    epochs = min(36, 19 + int(np.sqrt(n) / 23))
    batch_size = 384 if n >= 12000 else 192
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0028, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00025)
    best_loss = float("inf")
    best_logits = best = epoch_saved = None
    for epoch in range(epochs):
        net.train()
        for indices in torch.randperm(n).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            losses = F.cross_entropy(net(x[indices]), y[indices], reduction="none", label_smoothing=.012)
            mass = weights[y[indices]]
            (losses @ mass / mass.sum()).backward()
            optimizer.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            logits = net(vx) - correction
            losses = F.cross_entropy(logits, vy, reduction="none")
            loss = float(losses @ valid_weight / valid_weight.sum())
        if loss < best_loss - 1e-5:
            best_loss = loss
            best_logits = logits.numpy().copy()
            best = [
                (layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
                for layer in net if isinstance(layer, nn.Linear)
            ]
            best[-1][1][:] -= correction.numpy()
            epoch_saved = epoch + 1
        if epoch >= 12 and epoch + 1 - epoch_saved >= 7:
            break
    print("branch", seed, "width", x.shape[1], "best", epoch_saved, "loss", round(best_loss,5),flush=True)
    return best, best_logits, epoch_saved


def threshold_key(truth, predictions, support, required, baseline, bias):
    confusion = np.bincount(truth * CLASSES + predictions, minlength=CLASSES**2).reshape(CLASSES, CLASSES)
    hit = confusion.diagonal()
    count = confusion.sum(axis=0)
    accuracy = hit.sum() / len(truth)
    f1 = np.mean(2 * hit / np.maximum(1, support + count))
    tags = int(np.sum(count[1:] >= required[1:]))
    # Weight shortfall against always-Other heavily when exceeding it isn't feasible.
    above = accuracy > baseline + .0015
    regularized_f1 = f1 - .004 * np.linalg.norm(bias)
    utility = regularized_f1 + 0.68 * accuracy - 3.0 * max(0., baseline - accuracy)
    return (tags, above, utility, accuracy), (accuracy, f1, count.tolist())


def choose(logits, truth):
    support = np.bincount(truth, minlength=CLASSES)
    required = np.where(support > 0, np.clip(np.ceil(support * .12).astype(int), 1, 48), 0)
    baseline = support[0] / len(truth)

    def score(raw, bias):
        return threshold_key(truth, (raw + bias).argmax(axis=1), support, required, baseline, bias)

    best_choice = None
    for size in (1, 2, 3):
        for indices in combinations(range(len(logits)), size):
            raw = np.mean([logits[i] for i in indices], axis=0)
            # Global named-action preference, then small bounded class-specific offsets.
            best_bias = np.zeros(CLASSES)
            best_key, detail = score(raw, best_bias)
            for offset in np.linspace(-.55, .95, 16):
                bias = np.r_[0., np.full(CLASSES-1, offset)]
                key, stats = score(raw, bias)
                if key > best_key:
                    best_key, best_bias, detail = key, bias, stats
            for step in (.24, .12, .05):
                for name in range(1, CLASSES):
                    center = best_bias.copy()
                    choices = [center[name] - step, center[name] + step]
                    if required[name] > detail[2][name]:
                        rivals = np.arange(CLASSES) != name
                        margin = (raw[:, rivals] + center[rivals]).max(axis=1) - raw[:, name]
                        target = required[name] - 1
                        choices.append(np.partition(margin, target)[target] + 1e-5)
                    for shift in choices:
                        bias = center.copy()
                        bias[name] = np.clip(shift, -1.15, 2.25)
                        key, stats = score(raw, bias)
                        if key > best_key:
                            best_key, best_bias, detail = key, bias, stats
            if best_choice is None or best_key > best_choice[0]:
                best_choice = best_key, indices, best_bias, detail
    _, indices, bias, (accuracy, f1, counts) = best_choice
    return indices, bias, {
        "accuracy": float(accuracy),
        "alwaysOtherAccuracy": float(baseline),
        "macroF1": float(f1),
        "predicted": dict(zip(LABELS, counts)),
        "support": dict(zip(LABELS, support.tolist())),
    }


def merge(branches, offsets):
    """Concatenate parallel layers and average branch logits in the output layer."""
    first = np.concatenate([net[0][0] for net in branches], axis=1)
    first_bias = np.concatenate([net[0][1] for net in branches])
    h1, h2 = np.array([net[1][0].shape for net in branches]).T
    second = np.zeros((h1.sum(), h2.sum()), dtype=np.float32)
    i, j = 0, 0
    for net, a, b in zip(branches, h1, h2):
        second[i:i+a, j:j+b] = net[1][0]
        i, j = i+a, j+b
    second_bias = np.concatenate([net[1][1] for net in branches])
    last = np.concatenate([net[2][0] for net in branches], axis=0) / len(branches)
    last_bias = np.mean([net[2][1] for net in branches], axis=0) + offsets
    return [
        {"weight": w.tolist(), "bias": b.tolist()}
        for w, b in ((first, first_bias), (second, second_bias), (last, last_bias))
    ]


def train(x, y, vx, vy):
    """Fit only x/y. Use the separate validation games solely for model selection."""
    x, y = arrays(x, y)
    vx, vy = arrays(vx, vy)
    mean, spread = x.mean(axis=0), x.std(axis=0).clip(.10)
    z = torch.from_numpy(np.clip((x-mean)/spread, -6, 6))
    vz = torch.from_numpy(np.clip((vx-mean)/spread, -6, 6))
    prior = torch.from_numpy((np.bincount(y, minlength=CLASSES) + 1).astype(np.float32))
    prior /= prior.sum()
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(4, prev_threads))
        with torch.random.fork_rng(devices=[]):
            fits = [
                fit_branch(z, torch.from_numpy(y), vz, torch.from_numpy(vy), prior, settings, seed)
                for settings, seed in zip(BRANCHES, (41, 73, 127))
            ]
    finally:
        torch.set_num_threads(prev_threads)
    indices, bias, result = choose([f[1] for f in fits], vy)
    return {
        "architecture": "mlp",
        "model": "shuffled-adamw-ensemble",
        "labels": list(LABELS),
        "horizonSeconds": 1.5,
        "mean": mean.tolist(),
        "spread": spread.tolist(),
        "layers": merge([fits[i][0] for i in indices], bias),
        "validation": {
            **result,
            "selectedBranches": [i+1 for i in indices],
            "branchEpochs": [fit[2] for fit in fits],
            "classLogitOffsets": dict(zip(LABELS, bias.tolist())),
        },
    }
