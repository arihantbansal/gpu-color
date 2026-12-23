"""Compile the network in network.json into Blorange, a font that runs it.

A text engine applies a font's GSUB rules to each run of glyphs. Here glyphs are also
numbers. Every unit (the letter count, a neuron, or L, a, or b) owns a number line of
invisible glyphs, so swapping a glyph for the one u places along adds u. In order:

  letters   Each letter gains an invisible carrier. Carriers read their neighbors,
            become a trigram, then the small whole numbers that trigram weighs.
  neurons   Pairs on the same line are added until one number is left per neuron. It
            is divided by the letter count, then the bias and ReLU are applied.
  color     Each neuron becomes what it adds to L, a, and b, and those are added up.
            The totals pick a color, which spreads back over the letters.

Numbers are deleted once used, so only colored letters remain.

Features: `calt` runs the network on each word. `ss01` runs it on everything between
punctuation marks instead. `ss02` follows the text with one dab of paint per neuron,
sized by how active it is.

Run: uv run python build.py
"""

from __future__ import annotations

import string

import numpy as np
from colors import cielab_to_srgb, oklab_to_srgb, srgb_to_oklab
from fontTools import subset
from fontTools.colorLib.builder import buildCOLR, buildCPAL
from fontTools.otlLib import builder as otl
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent
from kerning import kerning_table
from layout import (
    BASE,
    IGNORE_BASES,
    IGNORE_LIGATURES,
    IGNORE_MARKS,
    LIGATURE,
    MARK,
    USE_FILTER,
    Gsub,
    gdef_table,
    layout_table,
)
from network import (
    BINS,
    COLORS,
    HERE,
    LAB_UNIT,
    LEVELS,
    MAX_TRIGRAMS,
    NEURONS,
    WEIGHT_LIMIT,
    Network,
    bin_of,
    load,
)

BASE_FONT = HERE / "base/Geist-SemiBold.ttf"
DIST = HERE.parent / "web/public/blorange"  # the web demo serves these files
FAMILY = "Blorange"
VERSION = "1.000"

UPPER, LOWER = string.ascii_uppercase, string.ascii_lowercase
LETTERS = UPPER + LOWER
UNICODES = [
    *range(0x20, 0x7F),
    *range(0xA0, 0x180),
    *range(0x2010, 0x2027),
    *(0x2030, 0x2039, 0x203A, 0x20AC, 0x2122, 0x2190, 0x2191, 0x2192, 0x2193, 0x2212),
]
# A phrase continues across these in ss01.
APOSTROPHES = [0x27, 0x2019]  # these also continue a word, as in "don't"
JOINERS = [0x20, 0xA0, 0x2D, 0x2010, 0x2011, *APOSTROPHES]

# Number lines. A unit has one line of totals and one of addends; see `halve`.
COUNT, FIRST_NEURON, UNITS = 0, 1, NEURONS + 1
SUM_LIMIT = WEIGHT_LIMIT * MAX_TRIGRAMS
LAB_LIMIT = 256
SUM_PASSES, LAB_PASSES = 6, 4  # 64 letters; 12 neurons and the offset

# OKLab lightness limits that keep pale and dark words visible on each background.
LIGHT_BACKGROUND_MAX = 0.82
DARK_BACKGROUND_MIN = 0.50
EXACT_PALETTE = 2

DAB_SIZES = 13
DAB_ADVANCE, DAB_CENTER, DAB_SMALLEST, DAB_LARGEST = 300, 262, 16, 160  # font units
DAB_FULL = 45  # activation level that fills a dab; neurons rarely go higher


def total(unit: int, value: int) -> str:
    return f"sum{unit}.{value}"


def addend(unit: int, value: int) -> str:
    return f"add{unit}.{value}"


def lab_total(channel: int, value: int) -> str:
    return f"lab{channel}.{value}"


def lab_addend(channel: int, value: int) -> str:
    return f"labadd{channel}.{value}"


def activation(neuron: int, level: int) -> str:
    return f"neuron{neuron}.{level}"


def dab(neuron: int, size: int) -> str:
    return f"dab{neuron}.{size}"


def circle(radius: float) -> Glyph:
    center, reach = (DAB_ADVANCE / 2, DAB_CENTER), radius * (2**0.5 - 1)
    corners = [(radius, reach), (reach, radius), (-reach, radius), (-radius, reach)]
    corners += [(-x, -y) for x, y in corners]
    pen = TTGlyphPen(None)
    # Off-curve points alone: TrueType puts the on-curve points between them.
    pen.qCurveTo(*((center[0] + x, center[1] + y) for x, y in corners), None)
    pen.closePath()
    return pen.glyph(round=round)


SUMS = range(-SUM_LIMIT, SUM_LIMIT + 1)
LABS = range(-LAB_LIMIT, LAB_LIMIT + 1)
# Totals have room past the limit, so a sum that goes too far lands on a glyph no rule
# reads instead of on the next line.
WIDE_LABS = range(-2 * LAB_LIMIT, 2 * LAB_LIMIT + 1)
NULL, STOP, GAP = "null", "stop", "gap"


class Compiler:
    """Adds the network's glyphs to a font, then the rules that run them."""

    def __init__(self, font: TTFont, network: Network) -> None:
        self.font, self.network = font, network
        cmap = font.getBestCmap()
        self.letter = {c: cmap[ord(c)] for c in LETTERS}
        self.letters = list(self.letter.values())
        # Letters and digits the network cannot read. Words with them stay plain.
        self.unreadable = [
            name
            for code, name in cmap.items()
            if (chr(code).isalnum() or chr(code) == "_") and name not in self.letters
        ]
        self.joiners = {cmap[u]: f"{cmap[u]}.join" for u in JOINERS if u in cmap}
        self.plain = {g: f"{g}.plain" for g in self.letters}
        self.colored = [{g: f"{g}.color{c}" for g in self.letters} for c in range(COLORS)]
        self.vectors: dict[tuple[int, ...], str] = {(0,) * NEURONS: "weights0"}
        for weights in network.weights.values():
            self.vectors.setdefault(weights, f"weights{len(self.vectors)}")
        self.classes: dict[str, int] = {g: BASE for g in self.letters}
        self.add_glyphs()
        self.gsub = Gsub(font)

    def add_glyphs(self) -> None:
        glyf, hmtx = self.font["glyf"], self.font["hmtx"]

        def add(name: str, glyph: Glyph, advance: tuple[int, int], glyph_class: int | None):
            glyf[name], hmtx[name] = glyph, advance
            if glyph_class:
                self.classes[name] = glyph_class

        def copy(source: str, name: str, glyph_class: int) -> None:
            component = GlyphComponent()
            component.glyphName, component.x, component.y = source, 0, 0
            component.flags = 0x0002 | 0x0200  # offsets are x/y; use base metrics
            glyph = Glyph()
            glyph.numberOfContours, glyph.components = -1, [component]
            add(name, glyph, hmtx[source], glyph_class)

        for source, name in self.joiners.items():
            copy(source, name, LIGATURE)
        for source, name in self.plain.items():
            copy(source, name, BASE)
        # Colors of one letter sit together, which keeps the kerning classes small.
        for source in self.letters:
            for colors in self.colored:
                copy(source, colors[source], BASE)

        invisible = [f"carrier.{c}" for c in LOWER]
        invisible += [f"pair.{a}{b}" for a in f"^{LOWER}" for b in LOWER]
        invisible += self.vectors.values()
        invisible += [total(u, v) for u in range(UNITS) for v in SUMS]
        invisible += [addend(u, v) for u in range(UNITS) for v in SUMS]
        invisible += [lab_total(c, v) for c in range(3) for v in WIDE_LABS]
        invisible += [lab_addend(c, v) for c in range(3) for v in LABS]
        invisible += [
            activation(j, level) for j in range(NEURONS) for level in range(LEVELS)
        ]
        invisible += [f"bin{c}.{b}" for c in range(3) for b in BINS[c]]
        for name in invisible:
            add(name, Glyph(), (0, 0), MARK)
        for name in (NULL, *(f"color{c}" for c in range(COLORS))):
            add(name, Glyph(), (0, 0), BASE)
        add(STOP, Glyph(), (0, 0), None)

        add(GAP, Glyph(), (DAB_ADVANCE, 0), LIGATURE)
        for size in range(DAB_SIZES):
            # Area, not radius, follows the activation.
            share = (size / (DAB_SIZES - 1)) ** 0.5
            radius = DAB_SMALLEST + (DAB_LARGEST - DAB_SMALLEST) * share
            add(dab(0, size), circle(radius), (DAB_ADVANCE, 0), LIGATURE)
            for neuron in range(1, NEURONS):
                copy(dab(0, size), dab(neuron, size), LIGATURE)
        self.font.setGlyphOrder(glyf.glyphOrder)

    def compile(self) -> None:
        self.to_null = self.gsub.single(
            {total(u, v): NULL for u in range(UNITS) for v in SUMS}
            | {lab_total(c, v): NULL for c in range(3) for v in WIDE_LABS}
        )
        self.read_letters()
        self.sum_neurons()
        self.activate()
        self.sum_colors()
        self.color_letters()
        self.font["GSUB"] = layout_table("GSUB", self.gsub.features, self.gsub.lookups)
        self.font["GDEF"] = gdef_table(self.classes, self.gsub.filters)

    def read_letters(self) -> None:
        gsub = self.gsub
        to_joiner = gsub.single(self.joiners, "ss01")
        cmap = self.font.getBestCmap()
        apostrophes = [cmap[u] for u in APOSTROPHES]
        inside = gsub.in_context(apostrophes, to_joiner, self.letters, self.letters)
        gsub.add([inside], "calt")

        blocked = self.unreadable + list(self.plain.values())
        to_plain = gsub.single(self.plain)
        gsub.add([gsub.in_context(self.letters, to_plain, before=blocked)], "calt")
        gsub.add([gsub.backward(self.plain, blocked)], "calt")

        gsub.multiple(
            {g: [g, f"carrier.{c.lower()}"] for c, g in self.letter.items()}, "calt"
        )

        number = {c: i + 1 for i, c in enumerate(LOWER)}
        carriers = {f"carrier.{c}": n for c, n in number.items()}
        pairs = {f"pair.{a}{b}": number[b] for a in f"^{LOWER}" for b in LOWER}
        to_pair = {
            number.get(a, 0): gsub.single({f"carrier.{b}": f"pair.{a}{b}" for b in LOWER})
            for a in f"^{LOWER}"
        }
        before = gsub.by_neighbor(carriers, carriers | pairs, to_pair, after=False)
        gsub.add([before], "calt", IGNORE_BASES)

        weights, zero = self.network.weights, (0,) * NEURONS
        to_vector = {
            number.get(c, 0): gsub.single(
                {
                    f"pair.{a}{b}": self.vectors[weights.get(f"{a}{b}{c}", zero)]
                    for a in f"^{LOWER}"
                    for b in LOWER
                }
            )
            for c in f"${LOWER}"
        }
        after = gsub.by_neighbor(pairs, pairs, to_vector, after=True)
        gsub.add([after], "calt", IGNORE_BASES)

        gsub.multiple(
            {
                name: [
                    total(COUNT, 1),
                    *(total(FIRST_NEURON + j, w) for j, w in enumerate(vector)),
                ]
                for vector, name in self.vectors.items()
            },
            "calt",
        )

    def halve(self, totals: list[str], addends: list[str], label: int, adders, seen: int):
        """Add up neighboring pairs on one line, leaving half as many numbers.

        A rule can only be looked up quickly by its first glyph, so the second of each
        pair moves to the addend line first. Then the rule for a first number u adds u
        to whatever addend follows and removes the first number.
        """
        gsub = self.gsub
        flags = IGNORE_BASES | IGNORE_LIGATURES | USE_FILTER
        pair = gsub.sequence([totals, totals], [(1, label)])
        gsub.add([pair], "calt", flags, seen)
        classes = {glyph: i + 1 for i, glyph in enumerate(totals)}
        second = len(totals) + 1
        rules = {
            i + 1: ([second], [(1, adder), (0, self.to_null)])
            for i, adder in enumerate(adders)
        }
        add = gsub.sequence_by_class(totals, classes | {a: second for a in addends}, rules)
        gsub.add([add], "calt", flags, seen)

    def delete(self, glyphs: list[str]) -> None:
        self.gsub.multiple({g: [] for g in glyphs}, "calt")

    def sum_neurons(self) -> None:
        gsub, order = self.gsub, self.font.getReverseGlyphMap()
        lines = [
            ([total(u, v) for v in SUMS], [addend(u, v) for v in SUMS])
            for u in range(UNITS)
        ]
        distance = order[addend(0, 0)] - order[total(0, 0)]
        label = gsub.shift(gsub.coverage(g for t, _ in lines for g in t), distance)
        addends = gsub.coverage(g for _, a in lines for g in a)
        adders = [gsub.shift(addends, u - distance) for u in SUMS]
        filters = [gsub.filter(t + a) for t, a in lines]
        for _ in range(SUM_PASSES):
            for (totals, additions), seen in zip(lines, filters):
                self.halve(totals, additions, label, adders, seen)
            self.delete([NULL])

    def activate(self) -> None:
        gsub, network = self.gsub, self.network
        neurons = range(NEURONS)
        divide = {
            count: gsub.single(
                {
                    total(FIRST_NEURON + j, s): activation(j, network.level(j, s, count))
                    for j in neurons
                    for s in range(-WEIGHT_LIMIT * count, WEIGHT_LIMIT * count + 1)
                }
            )
            for count in range(1, MAX_TRIGRAMS + 1)
        }
        any_sum = MAX_TRIGRAMS + 1
        counts = {total(COUNT, n): n for n in divide}
        sums = {total(FIRST_NEURON + j, v): any_sum for j in neurons for v in SUMS}
        rules = {
            count: ([any_sum] * NEURONS, [(i + 1, lookup) for i in neurons])
            for count, lookup in divide.items()
        }
        gsub.add([gsub.sequence_by_class(counts, counts | sums, rules)], "calt")

        def size(level: int) -> int:
            return min(DAB_SIZES - 1, -(-level * (DAB_SIZES - 1) // DAB_FULL))

        levels = [(j, level) for j in neurons for level in range(LEVELS)]
        gsub.multiple(
            {activation(j, n): [dab(j, size(n)), activation(j, n)] for j, n in levels}
            | {count: [GAP, count] for count in counts},
            "ss02",
        )
        # STOP keeps the totals of a very long phrase from running together.
        offset = [lab_total(c, int(v)) for c, v in enumerate(network.offset)]
        gsub.multiple(
            {count: [STOP, *offset] for count in counts}
            | {
                activation(j, n): [
                    lab_total(c, v) for c, v in enumerate(network.contribution(j, n))
                ]
                for j, n in levels
            },
            "calt",
        )

    def sum_colors(self) -> None:
        gsub, order = self.gsub, self.font.getReverseGlyphMap()
        lines = [
            ([lab_total(c, v) for v in LABS], [lab_addend(c, v) for v in LABS])
            for c in range(3)
        ]
        # The two kinds of line differ in length, so each channel has its own distance.
        distances = [order[lab_addend(c, 0)] - order[lab_total(c, 0)] for c in range(3)]
        for_channel = []
        for (totals, additions), distance in zip(lines, distances):
            addends = gsub.coverage(additions)
            for_channel.append(
                (
                    gsub.shift(gsub.coverage(totals), distance),
                    [gsub.shift(addends, u - distance) for u in LABS],
                    gsub.filter(totals + additions),
                )
            )
        for _ in range(LAB_PASSES):
            for (totals, additions), (label, adders, seen) in zip(lines, for_channel):
                self.halve(totals, additions, label, adders, seen)
            self.delete([NULL])
        self.delete([STOP])

    def color_letters(self) -> None:
        gsub = self.gsub
        gsub.single(
            {
                lab_total(c, v): f"bin{c}.{bin_of(c, v)}"
                for c in range(3)
                for v in WIDE_LABS
            },
            "calt",
        )
        by_lightness: dict[int, dict[tuple[str, ...], str]] = {b: {} for b in BINS[0]}
        for bins, color in self.network.bin_colors.items():
            names = tuple(f"bin{c}.{b}" for c, b in enumerate(bins))
            by_lightness[bins[0]][names] = f"color{color}"
        gsub.add([otl.buildLigatureSubstSubtable(m) for m in by_lightness.values()], "calt")
        spread = [
            gsub.backward(colored, [f"color{c}", *colored.values()])
            for c, colored in enumerate(self.colored)
        ]
        gsub.add(spread, "calt", IGNORE_LIGATURES | IGNORE_MARKS)
        self.delete([f"color{c}" for c in range(COLORS)])


def color_tables(compiler: Compiler) -> tuple:
    """COLR and CPAL, with palettes for light backgrounds, dark ones, and exact color."""
    network = compiler.network
    # A dab shows the color its neuron pushes toward.
    pushes = network.offset + network.output * network.peak[:, None] / 2
    dabs = srgb_to_oklab(cielab_to_srgb(pushes * LAB_UNIT))
    exact = np.vstack([network.palette, dabs])
    light, dark = exact.copy(), exact.copy()
    light[:, 0] = np.minimum(light[:, 0], LIGHT_BACKGROUND_MAX)
    dark[:, 0] = np.maximum(dark[:, 0], DARK_BACKGROUND_MIN)
    palettes = [
        [(*map(float, rgb), 1.0) for rgb in oklab_to_srgb(p)] for p in (light, dark, exact)
    ]
    layers = {
        name: [(source, c)]
        for c, colored in enumerate(compiler.colored)
        for source, name in colored.items()
    }
    for neuron in range(NEURONS):
        for size in range(DAB_SIZES):
            layers[dab(neuron, size)] = [(dab(0, size), COLORS + neuron)]
    colr = buildCOLR(layers, version=0, glyphMap=compiler.font.getReverseGlyphMap())
    return colr, buildCPAL(palettes, paletteTypes=[1, 2, 0])


def rename(font: TTFont) -> None:
    table = font["name"]
    copyright_line = table.getDebugName(0)
    license_line, license_url = table.getDebugName(13), table.getDebugName(14)
    table.names = []
    for name_id, text in {
        0: f"{copyright_line}. Modified as {FAMILY} by arihantbansal.",
        1: FAMILY,
        2: "Regular",
        3: f"{VERSION};{FAMILY}-Regular",
        4: FAMILY,
        5: f"Version {VERSION}",
        6: f"{FAMILY}-Regular",
        10: "A small neural network, written as substitution rules, colors each word.",
        11: "https://github.com/arihantbansal/gpu-color",
        13: license_line,
        14: license_url,
    }.items():
        table.setName(text, name_id, 3, 1, 0x409)
    font["head"].fontRevision = float(VERSION)
    font["OS/2"].usWeightClass = 400


def load_base() -> TTFont:
    options = subset.Options()
    options.layout_features = []
    options.hinting = False
    options.notdef_outline = True
    options.drop_tables += ["GSUB", "GPOS", "GDEF", "meta", "gasp"]
    font = TTFont(BASE_FONT, recalcTimestamp=False)
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=UNICODES)
    subsetter.subset(font)
    return font


def main() -> None:
    font = load_base()
    compiler = Compiler(font, load())
    compiler.compile()
    variants = {
        c: [compiler.plain[g], *(colored[g] for colored in compiler.colored)]
        for c, g in compiler.letter.items()
    }
    font["GPOS"] = kerning_table(font, BASE_FONT, variants)
    font["COLR"], font["CPAL"] = color_tables(compiler)
    font["post"].formatType = 3.0
    rename(font)

    out = DIST
    out.mkdir(exist_ok=True)
    font.save(out / f"{FAMILY}.ttf")
    web = TTFont(out / f"{FAMILY}.ttf", recalcTimestamp=False)
    web.flavor = "woff2"
    web.save(out / f"{FAMILY}.woff2")
    print(f"{len(font.getGlyphOrder()):,} glyphs, {len(compiler.gsub.lookups):,} lookups")
    for path in sorted(out.glob(f"{FAMILY}.*")):
        print(f"{path.name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
