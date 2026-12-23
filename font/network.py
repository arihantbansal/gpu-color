"""The font's network, evaluated the way the font evaluates it: in whole numbers."""

from __future__ import annotations

import json
import re
from functools import cache, cached_property
from itertools import product
from pathlib import Path

import numpy as np
from colors import cielab_to_srgb, srgb_to_oklab

HERE = Path(__file__).parent

NEURONS = 12
WEIGHT_LIMIT = 3
MAX_TRIGRAMS = 64  # per word or phrase; the font adds them up in six halvings
LEVELS = 128  # steps in one neuron's activation
COLORS = 512
LAB_UNIT = 2  # CIELAB units per step on the font's L, a, and b number lines
BIN = 3  # steps per bin when the three totals are matched to a color
BINS = [range(17), range(-16, 17), range(-16, 17)]  # L, a, b


def words(text: str) -> list[str]:
    return re.findall("[a-z]+", text.lower())


def trigrams(text: str) -> list[str]:
    """One per letter: the letter and its neighbors, with ^ and $ at word edges."""
    marked = [f"^{word}$" for word in words(text)]
    return [w[i : i + 3] for w in marked for i in range(len(w) - 2)]


def bin_of(channel: int, value: int) -> int:
    """The bin holding a total on the L, a, or b line. Far totals use the last bin."""
    bins = BINS[channel]
    return min(max(round(value / BIN), bins[0]), bins[-1])


class Network:
    """CIELAB = offset + output . relu(bias + mean of the trigrams' weights)."""

    def __init__(self) -> None:
        data = json.loads((HERE / "network.json").read_text())
        self.weights: dict[str, tuple[int, ...]] = {
            t: tuple(w) for t, w in data["trigrams"].items()
        }
        self.step: float = data["weight_step"]
        self.bias = np.array(data["bias"])
        self.output = np.array(data["output"]) * 100 / LAB_UNIT
        self.offset = np.rint(np.array(data["offset"]) * 100 / LAB_UNIT).astype(int)
        self.palette = np.array(data["palette"])  # OKLab
        self.peak = np.maximum(WEIGHT_LIMIT * self.step + self.bias, 1e-6)

    def sums(self, text: str) -> tuple[np.ndarray, int]:
        rows = [self.weights.get(t, (0,) * NEURONS) for t in trigrams(text)]
        return np.sum(rows, axis=0), len(rows)

    def level(self, neuron: int, total: int, count: int) -> int:
        """A neuron's activation, as one of LEVELS steps, for a sum of weights."""
        activation = max(0.0, total * self.step / count + self.bias[neuron])
        return min(LEVELS - 1, round(activation / self.peak[neuron] * (LEVELS - 1)))

    def contribution(self, neuron: int, level: int) -> list[int]:
        """What a neuron at this level adds to L, a, and b."""
        value = self.output[neuron] * self.peak[neuron] * level / (LEVELS - 1)
        return np.rint(value).astype(int).tolist()

    def levels(self, text: str) -> list[int]:
        totals, count = self.sums(text)
        return [self.level(j, int(totals[j]), count) for j in range(NEURONS)]

    def color(self, text: str) -> int:
        """The palette color the font gives a word (or phrase)."""
        parts = [self.contribution(j, level) for j, level in enumerate(self.levels(text))]
        total = np.sum(parts, axis=0) + self.offset
        return self.bin_colors[tuple(bin_of(c, int(v)) for c, v in enumerate(total))]

    @cached_property
    def bin_colors(self) -> dict[tuple[int, int, int], int]:
        """The palette color nearest the middle of each bin."""
        bins = list(product(*BINS))
        lab = np.array(bins, dtype=float) * BIN * LAB_UNIT
        points = srgb_to_oklab(cielab_to_srgb(lab))
        distance = np.linalg.norm(points[:, None] - self.palette, axis=2)
        return dict(zip(bins, distance.argmin(axis=1).tolist()))


@cache
def load() -> Network:
    return Network()
