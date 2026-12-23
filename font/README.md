# Blorange

![Five color phrases, each drawn in the color it describes](../web/public/blorange/card.png)

A font with a neural network inside. Type a color, real or invented, and the font works
out what it looks like. There is no script and no word list: the text engine runs the
network while it draws the letters.

[Try it](https://arihantbansal.com/gpu-color/blorange/)
· [Blorange.ttf](../web/public/blorange/Blorange.ttf) to install
· [Blorange.woff2](../web/public/blorange/Blorange.woff2) for the web (317 KB)

## Use it on a page

```css
@font-face {
  font-family: Blorange;
  src: url("Blorange.woff2");
  font-weight: 100 900; /* one weight; stops browsers faking a bold */
}

p {
  font-family: Blorange;
  font-palette: light; /* or dark, to match the background */
}
```

| Feature | On by default | What it does |
|---|---|---|
| `calt` | yes | Colors each word |
| `ss01` | no | Colors everything between punctuation marks as one phrase |
| `ss02` | no | Follows the text with a dab per neuron, sized by its activation |

The `light` palette darkens very pale colors and `dark` lightens very dark ones. The
third palette has the network's own lightness; use `base-palette: 2` in
`@font-palette-values`.

## How it works

Each letter, with its two neighbors, has 12 weights, one per neuron. Every weight is a
whole number from -3 to 3. A word's color is

```
CIELAB = offset + output · relu(bias + average of its letters' weights)
```

OpenType fonts can swap glyphs based on their neighbors. `build.py` turns the formula
into swaps:

1. **Letters become numbers.** Each letter gains 13 invisible glyphs: a count of one, and
   its 12 weights.
2. **Swapping is adding.** Each neuron owns a number line of invisible glyphs. Moving `u`
   places along it adds `u`. Neighboring numbers are added in pairs, so 64 letters need
   six rounds.
3. **Neurons fire.** One swap per neuron applies the average, the bias, and ReLU.
4. **Totals become a color.** Each neuron turns into what it adds to L, a, and b. Those
   are summed the same way, matched to one of 512 colors, and spread back over the
   letters. Then every number is deleted.

The arithmetic is exact: the tests compare the font with the same network in Python.

## Accuracy

Mean ΔE is 16.8 on 403 survey names held out of training, measured on the colors the
font draws. The larger gpu-color web model scores 17.2 on the same names. Those names
also chose the checkpoint and the best of six seeds, so treat the two as equal.

The network only knows spelling. It thinks ink is pink and snow is yellow. Everyday words
were given a gray target in training. The 250 most common stay close to gray, but about
one in five less common words still picks up a noticeable tint.

## Limits

- It reads unaccented Latin letters. Words with digits, or with Western or Central
  European accents, keep the text color. Words with other accents can come out half
  colored.
- A phrase that wraps onto a second line may change color, and browsers differ in how.
  With `ss02`, WebKit also wraps too early. Use `white-space: pre` for both.
- Pale colors are faint on white even in the `light` palette, so do not rely on it for
  text people must read.
- A phrase longer than 64 letters is read in pieces.
- Chromium turns `calt` off when `letter-spacing` is set. Add
  `font-feature-settings: "calt"` to turn it back on.
- Shaping takes about 8 µs per character in HarfBuzz on an M-series Mac, so it suits
  headings and short passages more than long documents.
- It is tested in HarfBuzz, Chromium, and WebKit. Office and design apps are untested.

## Build and test

```sh
uv run python build.py   # network.json to ../web/public/blorange, about 15 seconds
uv run pytest
```

fontTools prints a repacking warning during the build; it then packs the table itself.

To retrain, run `../training/scripts/fetch_data.sh` (about 900 MB) and
`uv run python -m color.prepare` in `../training`, then
`uv run --group train python train.py` here.

## Related fonts

- [Geist Mono Highlight](https://geist-mono-highlight.vercel.app/) compiled gpu-lexer
  into a font that colors code. It showed that a network fits in substitution rules.
- [ShaperNet](https://github.com/alesha-pro/weird-silicon) does the same for sentiment.
- [Color Coded](https://www.mixfont.com/experiments/color-coded) colors words from a
  table of 100,000.

The letters are [Geist](https://github.com/vercel/geist-font) SemiBold, so the font files
are under the [SIL Open Font License](OFL.txt), not this repository's MIT license.
