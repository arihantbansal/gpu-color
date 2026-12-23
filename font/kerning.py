"""Copy the base font's kerning onto the colored letters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import uharfbuzz as hb
from fontTools.otlLib import builder as otl
from fontTools.ttLib import TTFont
from layout import layout_table

KERNED = [*range(0x21, 0x7F), *range(0xC0, 0x180), 0x2013, 0x2014]
KERNED += [0x2018, 0x2019, 0x201C, 0x201D, 0x2026]


def measure(base: Path, chars: list[str]) -> np.ndarray:
    """Kerning between every pair of `chars`, found by shaping the base font."""
    font = hb.Font(hb.Face(hb.Blob.from_file_path(str(base))))
    features = {"calt": False, "liga": False, "ccmp": False}

    def advance(text: str, kern: bool) -> int:
        buffer = hb.Buffer()
        buffer.add_str(text)
        buffer.guess_segment_properties()
        hb.shape(font, buffer, features | {"kern": kern})
        return buffer.glyph_positions[0].x_advance

    plain = [advance(c, False) for c in chars]
    return np.array(
        [[advance(a + b, True) - w for b in chars] for a, w in zip(chars, plain)]
    )


def kerning_table(font: TTFont, base: Path, variants: dict[str, list[str]]):
    """A GPOS table in which every variant of a letter kerns like the letter."""
    cmap = font.getBestCmap()
    chars = [chr(u) for u in KERNED if u in cmap]
    kerning = measure(base, chars)

    def group(rows: np.ndarray) -> list[tuple[tuple[str, ...], int]]:
        """Characters with identical rows, as glyph classes with a sample row."""
        groups: dict[bytes, list[int]] = {}
        for i, row in enumerate(rows):
            if row.any():
                groups.setdefault(row.tobytes(), []).append(i)
        return [
            (
                tuple(
                    glyph
                    for i in members
                    for glyph in (cmap[ord(chars[i])], *variants.get(chars[i], ()))
                ),
                members[0],
            )
            for members in groups.values()
        ]

    pairs = {
        (first, second): (otl.buildValue({"XAdvance": int(kerning[i, j])}), None)
        for first, i in group(kerning)
        for second, j in group(kerning.T)
        if kerning[i, j]
    }
    subtable = otl.buildPairPosClassesSubtable(pairs, font.getReverseGlyphMap())
    return layout_table("GPOS", {"kern": [0]}, [otl.buildLookup([subtable])])
