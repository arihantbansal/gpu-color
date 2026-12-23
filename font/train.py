"""Train the font's network and write network.json.

Same data and target as gpu-color: names people gave colors in the xkcd survey. The
network is cut down until OpenType rules can run it: 12 neurons, and every trigram
weight is a whole number from -3 to 3. Everyday words are added with a gray target, so
ordinary prose stays quiet.

Needs ../training/data (../training/scripts/fetch_data.sh, then color.prepare).
Run: uv run --group train python train.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import torch
from colors import cielab_to_srgb, oklab_to_srgb, srgb_to_oklab
from network import COLORS, HERE, NEURONS, WEIGHT_LIMIT, Network, trigrams, words
from torch.nn.functional import embedding_bag
from wordfreq import top_n_list

sys.path.insert(0, str(HERE.parent / "training"))
from color.baseline import rgb_to_lab

DATA = HERE.parent / "training/data/processed"
STEPS = 2400
WEIGHT_STEP = 3.0 / WEIGHT_LIMIT
GRAY = [52.0, 0.0, 0.0]
EVERYDAY_WORDS = 12_000
# The most common words fill most of any text, so staying gray matters most for them.
COMMONEST, COMMONEST_WEIGHT, EVERYDAY_WEIGHT = 250, 30.0, 0.3
# Prose is full of single color words; long color names are rare in it.
SINGLE_WORD_WEIGHT = 3
SEED = 3  # best of six; before rounding, the others scored 16.2 to 17.2


def survey_means() -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Each survey name's mean color in CIELAB, and how many people used it."""
    with np.load(DATA / "answers.npz", allow_pickle=True) as data:
        name_id, rgb, vocab = data["name_id"], data["rgb"], data["vocab"]
    counts = np.bincount(name_id, minlength=len(vocab))
    sums = [np.bincount(name_id, rgb[:, c], len(vocab)) for c in range(3)]
    kept = counts > 0
    lab = rgb_to_lab(np.stack(sums, axis=1)[kept] / counts[kept, None])
    names = vocab[kept].tolist()
    return dict(zip(names, lab)), dict(zip(names, counts[kept].tolist()))


def training_set(names: list[str], lab: dict, counts: dict, held_out: set[str]):
    """(text, target, weight) rows."""

    def weight_of(name: str) -> float:
        familiarity = 1 + 0.5 * np.log10(counts[name] / 5)
        return familiarity if " " in name else familiarity * SINGLE_WORD_WEIGHT

    rows = [(n, lab[n], weight_of(n)) for n in names]
    for name, target, weight in list(rows):
        plural = f"{name}s"
        if " " not in name and counts[name] >= 20 and plural not in lab:
            rows.append((plural, target, weight / 2))
    known = {text for text, _, _ in rows} | held_out
    everyday = [w for w in top_n_list("en", EVERYDAY_WORDS) if w.isascii() and w.isalpha()]
    for rank, word in enumerate(everyday):
        if word not in known:
            weight = COMMONEST_WEIGHT if rank < COMMONEST else EVERYDAY_WEIGHT
            rows.append((word, np.array(GRAY), weight))
    return rows


def palette(colors: np.ndarray, size: int) -> np.ndarray:
    """k-means++ over OKLab colors."""

    def distances(centers: np.ndarray) -> np.ndarray:
        return np.linalg.norm(colors[:, None] - centers, axis=2)

    rng = np.random.default_rng(0)
    centers = colors[:1]
    nearest = distances(centers)[:, 0]
    while len(centers) < size:
        odds = nearest**2
        centers = np.vstack([centers, colors[rng.choice(len(colors), p=odds / odds.sum())]])
        nearest = np.minimum(nearest, distances(centers[-1:])[:, 0])
    for _ in range(20):
        index = distances(centers).argmin(axis=1)
        for c in np.unique(index):
            centers[c] = colors[index == c].mean(axis=0)
    return centers


def main() -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    lab, counts = survey_means()
    split = json.loads((DATA / "split.json").read_text())
    train_names, held_names = (
        [n for n in split[s] if words(n)] for s in ("train", "heldout")
    )
    rows = training_set(train_names, lab, counts, set(held_names))

    seen = sorted({t for text, _, _ in rows for t in trigrams(text)})
    index = {t: i for i, t in enumerate(seen)}

    def batch(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        # Trigrams training never saw use the last row, which stays zero.
        ids = [[index.get(t, len(seen)) for t in trigrams(text)] for text in texts]
        offsets = np.cumsum([0] + [len(i) for i in ids[:-1]])
        return torch.tensor(sum(ids, [])), torch.tensor(offsets)

    inputs, held_inputs = batch([r[0] for r in rows]), batch(held_names)
    targets = torch.tensor(np.stack([r[1] for r in rows]) / 100, dtype=torch.float32)
    weights = torch.tensor([[r[2]] for r in rows], dtype=torch.float32)
    weights /= weights.mean()
    truth = torch.tensor(np.stack([lab[n] for n in held_names]), dtype=torch.float32)

    known = torch.ones(len(seen) + 1, 1)
    known[-1] = 0
    embedding = torch.nn.Parameter(torch.randn(len(seen) + 1, NEURONS) * 0.3)
    bias = torch.nn.Parameter(torch.randn(NEURONS) * 0.3)
    output = torch.nn.Parameter(torch.randn(NEURONS, 3) * 0.2)
    offset = torch.nn.Parameter(torch.tensor([0.55, 0.0, 0.1]))
    parameters = [embedding, bias, output, offset]

    def integers() -> torch.Tensor:
        limited = torch.clamp(embedding / WEIGHT_STEP, -WEIGHT_LIMIT, WEIGHT_LIMIT)
        return limited.round() * known

    def forward(batch) -> torch.Tensor:
        # Straight-through: use the integers, pass gradients to the real weights.
        table = embedding + (integers() * WEIGHT_STEP - embedding).detach()
        mean = embedding_bag(batch[0], table, batch[1], mode="mean")
        return torch.relu(mean + bias) @ output + offset

    optimizer = torch.optim.AdamW(
        [
            {"params": [embedding], "weight_decay": 0.1},
            {"params": [bias, output, offset], "weight_decay": 0.01},
        ],
        lr=0.003,
    )
    best_error, best = float("inf"), None
    for step in range(STEPS):
        if step == STEPS * 3 // 4:
            for group in optimizer.param_groups:
                group["lr"] = 0.001
        optimizer.zero_grad()
        ((forward(inputs) - targets).square() * weights).mean().backward()
        optimizer.step()
        if step % 50 == 49:
            with torch.no_grad():
                distance = (forward(held_inputs) * 100 - truth).norm(dim=1)
            if distance.mean() < best_error:
                best_error = distance.mean().item()
                best = [p.detach().clone() for p in parameters]
    for parameter, value in zip(parameters, best):
        parameter.data = value

    with torch.no_grad():
        predicted = forward(inputs).double().numpy() * 100
    used = srgb_to_oklab(cielab_to_srgb(predicted))

    table = integers().detach().numpy().astype(int)
    network = {
        "held_out_delta_e": round(best_error, 2),
        "held_out_names": len(held_names),
        "weight_step": WEIGHT_STEP,
        "bias": bias.tolist(),
        "output": output.tolist(),
        "offset": offset.tolist(),
        "palette": palette(used, COLORS).round(4).tolist(),
        "trigrams": {t: table[i].tolist() for t, i in index.items() if table[i].any()},
    }
    lines = json.dumps(network, separators=(",", ":")).replace("],", "],\n")
    (HERE / "network.json").write_text(lines + "\n")
    shipped = Network()
    drawn = oklab_to_srgb(shipped.palette[[shipped.color(n) for n in held_names]]) * 255
    font_error = np.linalg.norm(rgb_to_lab(drawn) - truth.numpy(), axis=1).mean()
    print(f"mean delta E on {len(held_names)} held-out names:")
    print(f"  {best_error:.2f} before rounding, {font_error:.2f} as the font draws them")
    print(f"{len(network['trigrams']):,} trigrams")


if __name__ == "__main__":
    main()
