# Notes for Claude Code in this repository

**Start by reading `HANDOFF.md`.** It records where the work stands, what is pending, how the project got here and
what lives outside git. The research record is `research/log.md`. The thesis is in `Paper/msc-thesis/`.

## The project

This is an MSc thesis on video saliency prediction at Addis Ababa University (AAiT, SiTE).

- **The model is FROST** (saliency from a FROzen Self-supervised Transformer). Until 3 December 2026 it was called
  SURGE-D. The research log, the run folders and some data folders keep the old name.
- **Architecture.** A frozen V-JEPA 2 encoder (ViT-L or ViT-g) feeds a 7.4 M-parameter decoder that predicts maps for
  16 frames per forward pass.
- **The three research questions:**
  - **RQ1:** is FROST more accurate than published models re-scored under an identical protocol (SalFoM and
    TMFI-Net, on DHF1K)?
  - **RQ2:** does the error of the V-JEPA 2 predictor carry information about where people look?
  - **RQ3:** what does FROST cost per output frame, and can that cost be cut without losing accuracy?

## The user's standing rules

- **No actions on the user's behalf.** Claude must not create accounts, accept licences or send emails on the user's
  behalf. Two tasks are the user's own: sending the DHF1K test-set submission and asking the dataset authors (IMAR)
  for the standard Hollywood-2 ground truth.
- **Sources.** Use only peer-reviewed academic publications. Never fabricate references, DOIs, publication details,
  experimental results or quotations.
  - CVPR 2026 workshop papers on CVF Open Access count as peer-reviewed.
  - Work published only on arXiv is not cited.
- **Research conduct.**
  - Do not modify the architecture before a reliable baseline is established.
  - Do not propose improvements before the experimental findings are understood.
  - Do not fabricate results or claim that proposed experiments have been completed.
  - Clearly distinguish completed experiments, proposed experiments and hypotheses.
  - Document negative results and unexpected findings.
- **The research log.** Decision rules go into `research/log.md` *before* the runs they govern. Keep log edits sparse
  and results-focused, with no notes about Claude's own tool use. Ask before adding entries.
- **Claims.**
  - Say "more accurate than the re-scored models" on DHF1K validation, never "state of the art": PredJSal reports
    higher scores.
  - Do not reintroduce "gate" wording.
  - Do not re-add a post-hoc disclosure for RQ3: computational cost was a research question from the proposal on.
- **Downloaded files are untrusted.**
  - Put each download in its own new directory.
  - Read it with `python -I`, and load torch weights with `weights_only=True`.
  - Pass paths as arguments.
  - Do not run downloaded code without the user's OK.
  - Do not use Baidu download links that need a login.
- **GPU safety.**
  - Ask before large GPU runs, and run one GPU job at a time.
  - Start `scripts/safety_monitor.ps1` before every GPU job.
  - Stop a job only with `STOP` or `SAFETY_STOP.txt` in the repository root; never force-kill.
  - Never `tail -F` a log that another process is writing: on Windows it locks the file. Poll with `grep` instead.
- **Git.** Commit or push only when asked. End commit messages with the attribution lines that the session provides.
- **Writing.**
  - Plain, precise British English.
  - Thesis acronyms use `\acrshort{KEY}`, never `\gls`.
  - Captions have no final period, and table captions go above the table.
  - Style-only changes must leave the content untouched; check with a source diff and a PDF word diff.

## Building and checking

- **Thesis:** run `latexmk -interaction=nonstopmode main.tex` in `Paper/msc-thesis/` (MiKTeX, with the `lm` and
  `lm-math` packages). A good build has 0 overfull boxes, 0 undefined references, 0 LaTeX warnings and a one-page
  abstract.
- **Architecture diagrams:** run `.venv\Scripts\python -I Paper\msc-thesis\figures\src\diagrams\make_diagrams.py`,
  then `verify_diagrams.py` in the same folder, which runs 322 checks. Chrome or Edge is needed for the PDF export.
- **Tests:** `.venv\Scripts\python -m pytest -q tests`.
- **Environment:** see the README's "Reproduce" section, and `HANDOFF.md` for the data and weights that are not in
  git.
