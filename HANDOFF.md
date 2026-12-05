# Handoff: the state of the FROST project on 5 December 2026

This file lets a new Claude Code session, on this machine or another one, continue the work where it stopped. Read
it together with `CLAUDE.md`, which holds the user's standing rules.

- **Older notes.** Claude's memory notes from this machine are copied, unchanged, into `docs/claude-memory/` (as of
  5 December 2026). This file supersedes them wherever they differ.
- **Main sources.** The detailed record is `research/log.md`. The best summary of every experiment is
  `report/experiments-overview.md`.

---

## 1. Continuing on another device

1. **Get the code.** `git clone https://github.com/michael-099/SURGE.git`.
2. **Start Claude Code in the repository folder.** It loads `CLAUDE.md` automatically; ask it to read `HANDOFF.md`.
3. **Optional: restore the memory notes.** Copy `docs/claude-memory/*.md` into the new machine's memory folder for
   the project (`~/.claude/projects/<project-folder-slug>/memory/`). The slug depends on where the repository lives.
4. **The session transcript is not in git.** It contains personal account details and must not go into this public
   repository. To resume the literal session rather than its context, copy it by hand from this machine:
   `C:\Users\Researcher\.claude\projects\D--Research-SURGE\*.jsonl`.

**What git holds:**
- the code (`frost/`, `scripts/`, `configs/`, `tests/`, `bench/`);
- the research log;
- the reports;
- the thesis sources and the compiled `main.pdf`;
- the diagram generator;
- the scores and logs of every run, in `runs/`.

**What git does not hold** (copy it, or rebuild it, where needed):

| What | Where on the original machine |
|---|---|
| DHF1K (frames, annotations, scene cuts) | `D:/DHF1K` |
| Other datasets: UCF Sports, the six STAViS audio-visual sets and their fold lists, SALICON, Hollywood-2 frames and the Vig gaze maps, MVVA, AViMoS | `D:/Datasets/<name>/` (`extracted/` layouts) |
| V-JEPA 2 ViT-L and ViT-g encoders | Hugging Face cache (`facebook/vjepa2-vitl-fpc64-256`, `facebook/vjepa2-vitg-fpc64-256`) |
| V-JEPA 2.1 and UMT-L checkpoints | `D:/models/vjepa2_1/`, `D:/models/umt/` |
| Baselines: SalFoM and TMFI-Net code, their DHF1K weights, their validation maps; EZ-VSL; Light-ASD | `D:/Research/baselines/` (weights in `weights/`, TMFI-Net in `weights/tmfi/best_DHF1K.pth`) |
| Trained FROST checkpoints (`*.pt`, ignored by git) | `runs/<run>/best.pt`, e.g. `runs/vitg_s{0..5}/` |
| Per-video arrays (`.npz`, `.npy`, about 2 GB), two JSON dumps of 66 and 80 MB, smoke-test folders | `runs/` (about 2,050 files left untracked on purpose) |
| DHF1K test-set submission | `D:/DHF1K_submission/FROST-vitg.zip` (same maps as `SURGE-D-vitg.zip`) |

**Paths.** The code uses Windows paths from this machine (`D:/...`, set in `frost/config.py`, `frost/backbones.py`
and some scripts). Change them on another machine.

**Tools.**
- Python virtual environment (README, "Reproduce").
- PyYAML and fontTools for the diagrams.
- MiKTeX with the `lm-math` package; `latexmk` is in MiKTeX's per-user bin folder.
- Chrome or Edge for the diagram PDFs.
- poppler (`pdfinfo`, `pdffonts`, `pdftotext`), which comes with MiKTeX.
- The GPU used for every run is one RTX A5000 with 24 GB.

---

## 2. Where things stand

### The thesis
`Paper/msc-thesis/main.pdf` has 126 pages, and the build is clean. The outline:
- **Chapter 1:** introduction, research questions (§1.4), scope.
- **Chapter 2:** literature review.
- **Chapter 3:** related work. Table 3.1 summarises it, §3.4 covers SalFoM and PredJSal, §3.5 the 2024–2026
  challenges.
- **Chapter 4:** methodology. Figures 4.1–4.3 are the architecture diagrams, and §4.8.3 is the cost method.
- **Chapter 5:** experiments.
  - §5.2: evaluator. §5.3: model development.
  - §5.4: RQ1. §5.5: RQ2.
  - §5.6: RQ3. Its subsection §5.6.2 and Table 5.11 hold the new cost comparison with PredJSal.
- **Chapter 6:** conclusion.
- **Appendices A and B.**

### The research questions and their answers
- **RQ1 (accuracy):** yes, on DHF1K validation against both re-scored models.
  - The ViT-g ensemble reaches CC 0.6029, against SalFoM's 0.5639 and TMFI-Net's 0.5492.
  - It is better on all six metrics, also at each baseline's best blur.
  - It stays better under an identical causal protocol: +0.029 over SalFoM and +0.052 over TMFI-Net.
  - With ViT-L, only the ensemble is reliably better than SalFoM.
  - It is not "state of the art": PredJSal reports a validation CC of 0.610 with its own evaluation code.
- **RQ2 (predictive surprise):** the predictor's error is anti-correlated with fixations.
  - It adds about 0.06–0.07 bits per fixation beyond the simple cues, but with a negative weight.
  - A decoder that is given the error learns to ignore it.
- **RQ3 (cost):** offline, FROST ViT-g needs 0.328 TFLOPs per output frame.
  - That is about a ninth of SalFoM's encoder alone.
  - SalFoM needs 22–26× its time per frame, and TMFI-Net 9–11×.
  - By a count derived from PredJSal's paper, PredJSal's encoder alone needs at least 15.5× FROST's operations.
  - Causally, the saving is lost.
  - A stride of four and a decoder state across windows each halve the cost; both outcomes are inconclusive.

### What is outside the thesis
Other datasets, sound, decoder components, the learning curve, the second encoder and the systematic investigation
are recorded in the research log and in `report/` (see `report/experiments-overview.md`, Part 2). They left the thesis
on 26 November 2026, when it was cut to three research questions at the user's request (commit `65a45e9`).

### Documents in the repository
| File | What it is |
|---|---|
| `research/log.md` | The record: rules written before runs, then results (sections 0–18) |
| `report/experiments-overview.md` | Every experiment, the research question it served, why, and what it found |
| `report/research-questions-guide.md` | Study guide to the three research questions, for the defence |
| `report/claims-ledger.md` | Every claim by strength of evidence, with allowed wording (Q20 is the PredJSal cost) |
| `report/second-baseline-report.md` | TMFI-Net as a second baseline, the challenges, PredJSal (26–27 November) |
| `report/investigation.md` | The systematic investigation (log §15–16): limitations, research gaps |
| `report/critical-review.md`, `report/sota-advantage-analysis.md`, `report/architectural-novelty.md` | Earlier reviews (older thesis versions; their table and page numbers are outdated) |
| `Paper/msc-thesis/review/area-chair-review.md` | Area-chair-style review of the 10 November draft and the follow-up |
| `Paper/msc-thesis/figures/src/diagrams/README.md` | How Figures 4.1–4.3 are generated and verified |
| `SURGE_final_proposal.md` | The original proposal |

---

## 3. What the last sessions did (2–5 December 2026)

| Commit | Change |
|---|---|
| `0d1939c`, `fdcb9d2` | Model renamed FROST; code package `surge/` → `frost/` |
| `b6c6048` | Thesis: frames and positions numbered from 0; which positions serve which frames stated consistently |
| `42d6383` | Figures 4.1–4.3 generated from `figures/src/diagrams/frost_architecture.yaml`, verified by 322 checks |
| `7ec173c` | New §5.6.2 and Table 5.11, "Cost Compared with PredJSal", plus summaries in the abstract, Ch. 1, 3, 4, 6 and the discussion; guide and ledger updated |
| `afe5f9f` | `report/experiments-overview.md` |
| `a16403f` | 1,872 run result and log files committed (the arrays and oversize files were left out) |
| this commit | Ch. 2 and 3: the cost of full fine-tuning; the datasets that the compared models report; PredJSal's UCF Sports result and reported cost; Table 3.1 fixed; this handoff |

**How the PredJSal comparison was made.** Source: Chaldaiopoulos et al., CVPR 2026 Workshops, pp. 1667–1676, PDF
from CVF Open Access. Its code was **not** run.
- **What it does.** PredJSal fine-tunes V-JEPA 2 ViT-g on 16 frames at 256 × 256 and predicts the last frame, with a
  sliding window of stride 1. So its encoder runs once per output frame. By the thesis's count, that is 5.088 TFLOPs
  per frame for the encoder alone.
- **What it reports.**
  - About 11 frames per second for one model on an A100 64 GB at batch 8; about 2.8 frames per second for its
    four-model ensemble.
  - Training on one A100 64 GB at batch 1 in FP16, at 2.9 iterations per second: 11–12 h for three epochs on its
    1,100 challenge videos.
  - A size of 4,229 MB per model, and UCF Sports CC 0.735.
- **The DHF1K training estimate.** About 6 h: the 600 training videos contain 21,351 non-overlapping 16-frame clips,
  and 3 epochs at 2.9 iterations per second take that long.
- **FROST's figures.** About 31 minutes per ViT-g model, with a peak of 10.0 GB on the RTX A5000, and 29.6 MB per
  trained decoder.

---

## 4. Open items

### The user's own tasks (Claude must not do these)
- **DHF1K test set.** Send `D:/DHF1K_submission/FROST-vitg.zip` to the DHF1K authors. When the scores arrive, add them
  to Chapters 5 and 6 and the abstract, where test results are currently described as pending.
- **Hollywood-2.** Ask IMAR, the dataset's authors, for the standard Hollywood-2 ground truth. Until it arrives, the
  Hollywood-2 numbers use the open Vig et al. gaze data and are not comparable with published results.
- **Title page.** Name, advisor(s), department, degree and submission date (it currently says November 2026); the
  AAiT logo (`Paper/msc-thesis/figures/aait-logo.png`); the acknowledgment and the dedication.

### Offered by Claude, awaiting the user's decision
- **Measure PredJSal's cost directly.** Count and time PredJSal's released code (github.com/KChald/PredJSal) on the
  A5000 with random weights, as was done for TMFI-Net. That would turn the derived 15.5× into a measurement. It needs
  the user's OK to run downloaded code, plus a short GPU job with the safety monitor started first.
- **An appendix of results on other datasets,** descriptive and outside the research questions. On UCF Sports, the
  ViT-g ensemble reaches CC 0.735, level with PredJSal's 0.735 and below ViNet-E's 0.744; TMFI-Net reports 0.707 and
  SalFoM 0.631. These numbers come from other evaluation code. The appendix would also cover the STAViS datasets, and
  Hollywood-2 with the open gaze data (not comparable).
- **`.gitignore` rules** for the untracked arrays and smoke-test folders.

### Known caveats
- **TMFI-Net's datasets.** Its paper is closed access, and its abstract mentions "four video saliency datasets"
  without naming them. The thesis keeps that wording.
- **Accuracy against PredJSal.** PredJSal's scores come from its own evaluation code. Its released code keeps the
  checkpoint with the best CC on a validation folder, which its example DHF1K configuration sets to the DHF1K
  validation set. No PredJSal model trained on DHF1K is public, so it cannot be re-scored.
- **Causal use.** Causal FROST has no cost advantage: it needs about as many operations as PredJSal's encoder, and
  more than TMFI-Net.

---

## 5. History in brief

- **5 November.** Setup and validation of the evaluator.
  - Encoder choice: V-JEPA 2 beat V-JEPA 2.1 and UMT-L.
  - The surprise test was negative.
  - Main program: frozen ViT-L, LoRA rejected, single-seed ablations.
- **6–9 November.**
  - DHF1K validation with ViT-L, and UCF Sports.
  - The STAViS datasets and Hollywood-2 (open gaze data).
  - DHF1K test maps.
  - ViT-g adopted, and seed ensembles.
  - Not adopted: training on all 600 videos, 32-frame clips, audio fusion.
  - ViT-g on all datasets.
- **10–11 November.** The thesis draft and an area-chair-style review. Follow-up: seeds, frozen UMT-L on validation,
  the SalFoM blur grid, the causal control, three-seed ablations, the learning curve, incremental information, the
  mask-token fix and timing.
- **12–14 November.** Pilots for a new architecture: a second frozen encoder, a speaker branch (dropped), a decoder
  modulated by the predictor's error, and sound-source maps. None was adopted.
- **15–17 November.** The systematic investigation (log §15) and the decoder state across windows (log §16, not
  adopted).
- **19–26 November.** Cost became a research question. Then, on 26 November, the thesis was cut to three research
  questions at the user's request; cost has been a question since the proposal.
- **26 November – 1 December.** TMFI-Net became the second re-scored baseline (log §17). PredJSal and the challenges
  were added. The "gate" wording was removed.
- **1–3 December.** A consistency check: every table was recomputed and every reference verified.
- **3 December.** Rename to FROST; architecture diagrams.
- **5 December.** The PredJSal cost comparison, the experiments overview, the run outputs, and the literature review
  and related-work updates.
