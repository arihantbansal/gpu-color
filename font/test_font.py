"""Shape text with the built font and compare it with the network it was compiled from."""

import random
import string
from pathlib import Path

import numpy as np
import pytest
import uharfbuzz as hb
from build import (
    BASE_FONT,
    DARK_BACKGROUND_MIN,
    DIST,
    EXACT_PALETTE,
    LIGHT_BACKGROUND_MAX,
)
from colors import srgb_to_oklab
from fontTools.ttLib import TTFont
from network import COLORS, MAX_TRIGRAMS, NEURONS, load

FONT = DIST / "Blorange.ttf"
PHRASE = {"ss01": True}

network = load()
tables = TTFont(FONT)
order = tables.getGlyphOrder()
layer_color = {
    order.index(name): layers[0].colorID
    for name, layers in tables["COLR"].ColorLayers.items()
}
fonts = {
    path: hb.Font(hb.Face(hb.Blob.from_file_path(str(path)))) for path in (FONT, BASE_FONT)
}


def shape(text: str, features: dict | None = None, path: Path = FONT) -> hb.Buffer:
    buffer = hb.Buffer()
    buffer.add_str(text)
    buffer.guess_segment_properties()
    hb.shape(fonts[path], buffer, features or {})
    return buffer


def drawn(text: str, features: dict | None = None) -> list[int | None]:
    """The palette color of each character, or None for the text color."""
    glyphs = shape(text, features).glyph_infos
    assert len(glyphs) == len(text), "numbers were left behind in the text"
    return [layer_color.get(g.codepoint) for g in glyphs]


def expected(text: str) -> list[int | None]:
    color = network.color(text)
    return [color if c.isalpha() else None for c in text]


def test_font_agrees_with_the_network_on_real_trigrams():
    rng = random.Random(0)
    pieces = [t.strip("^$") for t in network.weights]
    for _ in range(1500):
        word = "".join(rng.choices(pieces, k=rng.randint(1, 5)))
        assert drawn(word) == expected(word), word


def test_font_agrees_with_the_network_on_random_letters():
    rng = random.Random(1)
    for length in [*range(1, 33)] * 8:
        word = "".join(rng.choices(string.ascii_letters, k=length))
        assert drawn(word) == expected(word), word


@pytest.mark.parametrize(
    "phrase",
    ["dusty rose at dusk", "Sea At Midnight", "blue-green", "grandma's sofa", "old  penny"],
)
def test_phrase_mode_reads_the_whole_phrase(phrase):
    assert drawn(phrase, PHRASE) == expected(phrase)
    assert drawn(phrase) != drawn(phrase, PHRASE)


def test_punctuation_separates_phrases():
    text = "burnt orange, sea at midnight. moss"
    parts = ["burnt orange", ",", " sea at midnight", ".", " moss"]
    assert drawn(text, PHRASE) == [
        color
        for part in parts
        for color in (expected(part) if part.strip(",.") else [None])
    ]


def test_colored_letters_keep_their_shape():
    layers = tables["COLR"].ColorLayers
    for letter in string.ascii_letters:
        plain = shape(letter, {"calt": False}).glyph_infos[0].codepoint
        colored = shape(letter).glyph_infos[0].codepoint
        variants = range(colored - network.color(letter), colored + 1)
        assert {layers[order[v]][0].name for v in variants} == {order[plain]}, letter


def test_words_do_not_affect_each_other():
    words = ["the", "brass", "lantern", "threw", "amber", "light", "over", "wet", "slate"]
    colors = drawn(" ".join(words))
    joined = expected(words[0])
    for word in words[1:]:
        joined += [None, *expected(word)]
    assert colors == joined


def test_apostrophe_stays_inside_a_word():
    assert drawn("don't") == expected("don't")
    assert drawn("\u2018red\u2019") == [None, *expected("red"), None]


@pytest.mark.parametrize(
    "text", ["café", "Éclair", "3am", "mp3s", "snake_case", "1984", "—"]
)
def test_words_it_cannot_read_stay_plain(text):
    assert drawn(text) == [None] * len(text)


@pytest.mark.parametrize("length", [MAX_TRIGRAMS - 1, MAX_TRIGRAMS, MAX_TRIGRAMS + 1, 700])
def test_very_long_words_still_come_out_as_colored_letters(length):
    colors = drawn("orange" * (length // 6) + "o" * (length % 6))
    assert None not in colors
    if length <= MAX_TRIGRAMS:
        assert len(set(colors)) == 1


def test_dabs_follow_each_word():
    colors = [
        layer_color.get(g.codepoint) for g in shape("moss", {"ss02": True}).glyph_infos
    ]
    assert colors[:4] == expected("moss")
    assert colors[4:] == [None, *(COLORS + j for j in range(NEURONS))]


def test_dab_size_follows_activation():
    glyf = TTFont(FONT)["glyf"]
    ids = [g.codepoint for g in shape("blue", {"ss02": True}).glyph_infos][5:]
    widths = []
    for i in ids:
        glyph = glyf[order[i]]
        glyph.recalcBounds(glyf)
        widths.append(glyph.xMax - glyph.xMin)
    levels = network.levels("blue")
    ranked = [w for _, w in sorted(zip(levels, widths))]
    assert ranked == sorted(ranked)
    assert widths[levels.index(max(levels))] > 3 * widths[levels.index(0)]


def test_calt_off_turns_the_network_off():
    glyphs = shape("red blue", {"calt": False}).glyph_infos
    assert len(glyphs) == 8
    assert not any(g.codepoint in layer_color for g in glyphs)


def test_spacing_matches_the_base_font():
    text = "To Violet: AVOCADO, Yellow! \u0100V \u201cTawny\u201d dark blue, r\u00f4le"
    advances = [
        [p.x_advance for p in shape(text, {"liga": False}, path).glyph_positions]
        for path in (FONT, BASE_FONT)
    ]
    assert advances[0] == advances[1]


def test_each_letter_keeps_its_own_cursor_position():
    assert [g.cluster for g in shape("dusty rose", PHRASE).glyph_infos] == list(range(10))


def test_palettes_are_opaque_and_visible():
    palettes = [
        np.array([(c.red, c.green, c.blue, c.alpha) for c in p]) / 255
        for p in tables["CPAL"].palettes
    ]
    light, dark, exact = (srgb_to_oklab(p[:, :3])[:, 0] for p in palettes)
    assert all(p[:, 3].min() == 1 for p in palettes)
    assert light.max() < LIGHT_BACKGROUND_MAX + 0.01
    assert dark.min() > DARK_BACKGROUND_MIN - 0.01
    readable = (exact < LIGHT_BACKGROUND_MAX) & (exact > DARK_BACKGROUND_MIN)
    for palette in palettes[:2]:
        np.testing.assert_allclose(
            palette[readable], palettes[EXACT_PALETTE][readable], atol=0.004
        )


def test_web_font_matches_the_installable_font():
    web = TTFont(FONT.with_suffix(".woff2"))
    for tag in ("GSUB", "GPOS", "GDEF", "COLR", "CPAL", "cmap", "hmtx"):
        assert web.getTableData(tag) == tables.getTableData(tag), tag
