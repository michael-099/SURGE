# Architecture diagrams of FROST

Three figures of Chapter 4, generated from a structured specification of the architecture.

| Thesis | PDF (included by the thesis) | SVG (editable) | Content |
|---|---|---|---|
| Figure 4.1, `fig:architecture` | `figures/frost_main.pdf` | `figures/svg/frost_main.svg` | the whole pipeline, from the input clip to the map of a frame |
| Figure 4.2, `fig:modules` | `figures/frost_modules.pdf` | `figures/svg/frost_modules.svg` | (a) a branch of the feature pyramid, (b) the (2+1)D residual block, (c) head, auxiliary heads, centre prior and loss |
| Figure 4.3, `fig:windows` | `figures/frost_temporal.pdf` | `figures/svg/frost_temporal.svg` | (a) sampling, tubelets, time steps and central positions of one window, and the per-frame post-processing; (b) how windows tile a video (Algorithm 4.1) |

The captions are in `chapters/04-methodology.tex`. All three figures are drawn at the text width of the thesis
(439.4 pt = 15.5 cm), so their font sizes are the printed sizes (6 to 8 pt). The fonts are Latin Modern Sans and
Latin Modern Math, the fonts of the thesis.

## Files

- `frost_architecture.yaml`: the specification. Each node (component, operation or tensor) and edge (connection)
  has an id, its label, the sizes where known, the figures it appears in, the place in the thesis that states it
  (`src`) and, for cross-checking, the code that implements it (`code`). It also lists the details that the
  thesis does not state (`not_stated`) and the inconsistencies of the thesis found while drawing (`discrepancies`).
- `make_diagrams.py`: builds the SVGs and prints them to PDF with headless Chrome or Edge.
- `fig_main.py`, `fig_modules.py`, `fig_temporal.py`: the layout of each figure.
- `common.py`: colours, font sizes, the specification reader and the drawing helpers.
- `svgkit.py`: fonts (measured with fontTools, embedded as subsets), the label markup, primitives and layout checks.
- `verify_diagrams.py`: checks of the specification against the implementation and of the output files.
- `assets/`: the example frames and map drawn in Figures 4.1 and 4.3 (see `assets/README.md`).

## Building

```
.venv\Scripts\python -I Paper\msc-thesis\figures\src\diagrams\make_diagrams.py            # all figures
.venv\Scripts\python -I Paper\msc-thesis\figures\src\diagrams\make_diagrams.py --figs main
.venv\Scripts\python -I Paper\msc-thesis\figures\src\diagrams\verify_diagrams.py
```

Then rebuild the thesis (`latexmk main.tex`). Requirements: PyYAML and fontTools (in the project environment);
Chrome or Edge for the PDF export; `pdfinfo` and `pdffonts` (poppler, part of MiKTeX) for the verification; the
Latin Modern OpenType fonts of the TeX packages `lm` and `lm-math` (MiKTeX: `miktex packages install lm-math`), or a
folder with them in `FROST_FONT_DIR`.

## Editing

- **Text and numbers**: change the label in `frost_architecture.yaml` or the text in `fig_*.py` and rebuild. Labels
  accept a small LaTeX-like markup: plain text, and math between `$...$` (`\times`, `\to`, `\uparrow`, `\ell`,
  `\phi`, `\theta`, `\mathcal{R}`, `\hat{S}`, `\log`, sub- and superscripts, `{,}`).
- **Layout**: positions are in points in `fig_*.py`; the build reports overlapping elements, lines that cross a
  component or a label, and text wider than its box (`--strict` turns the reports into an error).
- **In an SVG editor** (Inkscape, Illustrator): each component and connection is a group whose id is its
  specification id (`node.P4`, `edge.lat8`, ...) and carries the thesis reference in `data-src`. Text is text. The
  fonts are embedded for browsers; an editor needs Latin Modern Sans and Latin Modern Math installed, and edits made
  there are lost when the figures are regenerated.

## Verification

`make_diagrams.py` draws only the nodes and edges that the specification lists for a figure and stops if one of them
is not drawn. `verify_diagrams.py` (322 checks, all passing on 3 December 2026):

1. every tensor size in the specification against a forward pass of the decoder of `frost/model.py` (random weights
   and random encoder taps on the CPU; no checkpoint, no GPU), for the widths of ViT-L (1024) and ViT-g (1408):
   pyramid levels, concatenation (512 channels), decoder levels, head (128 channels), logits, auxiliary logits,
   outputs at 16 × 64 × 64, prior (64 × 64, 41 parameters, K = 8);
2. the trained parameters, 6,992,684 (ViT-L) and 7,385,900 (ViT-g), against the 6.99 M and 7.39 M of the thesis;
3. the window arithmetic of Figure 4.3 against `inference_windows` of `frost/data.py` on a 70-frame video: sampled
   indices with clamping, the position of every served frame, and that the served frames tile the video;
4. that every node and edge cites the thesis, that every `node.*` and `edge.*` group of the SVGs is a specification
   id, and that every specification item of a figure is in its SVG;
5. that each PDF has one page of the text width, with all fonts embedded as subsets.

## What the diagrams leave out

The thesis does not state these details, so they are not drawn (the code is given for information):

- the number of groups of the group normalisation (code: 32 groups of 8 channels);
- the biases of the convolutions (code: none in the two convolutions of each (2+1)D block);
- the inside of the V-JEPA 2 transformer blocks (attention, MLP, position encoding);
- the temporal resampling of the auxiliary logits is stated only in the listing of Appendix B.4 (trilinear, like the
  main logits); the prose says that they are upsampled to 64 × 64.

## Inconsistencies of the thesis found while drawing (fixed)

Fixed on 3 December 2026 (commit b6c6048), before the figures were inserted:

- Section 4.4.4 wrote "L_t for t = 1, ..., T", while Eq. 4.2 and Algorithm 4.1 number positions from 0; it now writes
  t = 0, ..., T−1.
- Section 4.2 said that only the central positions are used for training and inference; in Algorithm 4.1 the last
  frame that a window serves, b + 23, is the mean of the maps at positions 11 and 12. Section 4.2 now says that the
  central positions are used for training and serve the frames n_4 to n_12 − 1 at inference, and Sections 4.5.5 and
  4.7 state the half weight of position 12.
- Section 4.2 numbered the frames I_1, ..., I_N and Algorithm 4.1 I_0, ..., I_{N−1}; Section 4.2 now uses
  I_0, ..., I_{N−1}.
