# A second baseline, cost against TMFI-Net, and the 2024–2026 challenges

> **Name.** Since 3 December 2026 the model is called **FROST** (saliency from a FROzen Self-supervised Transformer). This document uses the new name; the research log, the code (`surge/`) and the run folders keep the former name, SURGE-D.

*Report written before any change to the thesis (2026-11-26; TMFI-Net's accuracy added 2026-11-27, §2b). Nothing in
`Paper/msc-thesis/` has been changed and nothing has been committed. The rules for the new measurements are in
`research/log.md` §17, written at 17:20 on 2026-11-26, before any TMFI-Net count, timing or map.*

## 1. Status

| Request | Status |
|---|---|
| Reword RQ1 so the claim does not rest on SalFoM | **Proposed** (§5), not applied |
| Re-score TMFI-Net on DHF1K val | **Done** (§2b). The reproduction check passed (val CC 0.5492 against the published 0.554). Every FROST model is more accurate than TMFI-Net, offline and under the identical causal protocol |
| Cost of FROST against TMFI-Net (RQ3) | **Done** (§2a). Offline FROST is cheaper; the criterion fixed in advance holds |
| Challenge entries 2024–2026 | **Done** (§3). AIM 2024 and NTIRE 2026; all four sources are peer-reviewed and were read in full |
| No claim beyond "better than SalFoM" | §4–§5. Because of PredJSal, one statement in the thesis is now false and two need qualifying |

## 2a. Cost against TMFI-Net (RQ3): completed

Protocol (log §17A). Operations: PyTorch FLOP counter on one clip, two operations per multiply–add, attention products
included. TMFI-Net was counted with its released model definition: 32 frames at 224×384, one map per pass, so the count
per pass is the count per output frame. Time: the protocol of 13D (bf16, random input already on the GPU, 10 warm-up
and 50 timed passes, median), with all four models timed in the same session on the RTX A5000. TMFI-Net was timed with
random weights, which do not change the time.

| Model | TFLOPs per output frame | ms per output frame, batch 1 | batch 8 |
|---|---|---|---|
| FROST ViT-L, offline | 0.114 | 5.08 | 3.12 |
| FROST ViT-g, offline | 0.328 | 10.25 | 7.64 |
| **TMFI-Net** (one pass per frame) | **0.715** (backbone 0.601) | **92.25** | **85.51** |
| SalFoM (TFLOPs: encoder only) | 2.866 | 234.85 | 206.55 |
| FROST ViT-L, causal | 1.822 | 81.3 | 49.9 |
| FROST ViT-g, causal | 5.255 | 164.1 | 122.3 |

- **Offline, the criterion holds.** TMFI-Net needs 9.0× (batch 1) and 11.2× (batch 8) the time per output frame of
  FROST ViT-g; the rule required at least 2× at both batch sizes. In operations, ViT-g needs 2.2× fewer than
  TMFI-Net and ViT-L 6.3× fewer; in time, ViT-L is 18× and 27× faster.
- **Causal, there is no advantage.** Causal FROST needs more operations than TMFI-Net: 2.5× with ViT-L and 7.3× with
  ViT-g. In time, causal ViT-L takes 0.88× (batch 1) and 0.58× (batch 8) of TMFI-Net's time: it is faster at
  batch 8, but at batch 1 its times varied (IQR 77.8–118.4 ms, against 92.3 ms for TMFI-Net), so a difference there is
  not established. Causal ViT-g is slower (1.78× and 1.43×). As with SalFoM, the cost advantage is an offline one.
- SalFoM against offline ViT-g in this session: 22.9× and 27.0×, consistent with the thesis's "22 to 26 times".
- Files: `runs/review/tmfi/flops.json`, `runs/review/tmfi/timing.json`, `scripts/tmfi_net.py` (new),
  `scripts/time_inference.py` (adds a `tmfi` option; the existing models are unchanged).

## 2b. Accuracy against TMFI-Net (RQ1): completed (2026-11-27)

**Weights.** The authors' Baidu share holds one file, `best_DHF1K.pth`. I downloaded a copy linked on Google Drive
from a fork of the repository (github.com/suayder/TMFI-Net) instead, because the share needs an account. The copy is
the authors' file:
- it has the same size to the byte, 246,169,661 bytes;
- the hash that Baidu records for the authors' file, which Baidu builds from 4 MiB blocks, equals the copy's;
- it loads strictly into the released model.

**Reproduction (log §17B).** TMFI-Net's released test procedure ran on all 60,273 val frames, taking 2.8 h on the GPU.
- **CC:** 0.5492 as released, against the published 0.554. The gap of −0.0048 is within the ±0.01 fixed in advance.
- **SIM:** 0.406, against the published 0.428. This evaluator's SIM is 0.022 lower than TMFI-Net's code (log §1),
  which accounts for the gap.
- **NSS and AUC-J:** 3.177 and 0.918, against the published 3.201 and 0.924.

**Blur grid.** TMFI-Net's best val CC is at σ 12, 0.5516; this is its upper bound. It is below SalFoM's upper bound of
0.5741, so TMFI-Net is the weaker of the two re-scored baselines.

| DHF1K val, all frames | CC | NSS | SIM | KLD ↓ | AUC-J | sAUC |
|---|---|---|---|---|---|---|
| TMFI-Net as released | 0.5492 | 3.177 | 0.4059 | 1.349 | 0.9177 | 0.7398 |
| TMFI-Net, best blur (σ 12) | 0.5516 | 3.137 | 0.3983 | 1.343 | 0.9206 | 0.7444 |
| SalFoM, best blur (σ 16) | 0.5741 | 3.265 | 0.4009 | 1.280 | 0.9277 | 0.7557 |
| FROST ViT-g, single | 0.6003 | 3.457 | 0.4531 | 1.170 | 0.9308 | 0.7709 |
| FROST ViT-g, ensemble | 0.6029 | 3.486 | 0.4574 | 1.160 | 0.9314 | 0.7680 |

**Paired tests** (100 videos, 10,000 resamples). ΔCC is FROST minus TMFI-Net at σ 12, with 95 % intervals:

| FROST | Offline, all frames | Causal, every 10th frame (identical protocol) |
|---|---|---|
| ViT-L seed 0 | +0.0320 [+0.0188, +0.0465] | +0.0338 [+0.0208, +0.0479] |
| ViT-L seed 1 | +0.0288 [+0.0158, +0.0427] | +0.0263 [+0.0130, +0.0404] |
| ViT-L seed 2 | +0.0356 [+0.0219, +0.0504] | +0.0288 [+0.0152, +0.0437] |
| ViT-L ensemble | +0.0394 [+0.0262, +0.0536] | +0.0396 [+0.0266, +0.0538] |
| ViT-g seed 0 | +0.0487 [+0.0351, +0.0632] | +0.0474 [+0.0336, +0.0622] |
| ViT-g seed 1 | +0.0432 [+0.0296, +0.0574] | +0.0409 [+0.0269, +0.0555] |
| ViT-g seed 2 | +0.0441 [+0.0297, +0.0591] | +0.0421 [+0.0280, +0.0572] |
| ViT-g ensemble | +0.0513 [+0.0376, +0.0657] | **+0.0517 [+0.0380, +0.0662]** (primary test) |

**Reading, under the rules fixed in advance:**
- **Offline:** "better than TMFI-Net" holds for every FROST model, on all six metrics. That includes the ViT-L single
  models, which are not better than SalFoM at its best blur.
- **Identical protocol:** the primary test passes, and the causal ViT-g ensemble is better than TMFI-Net on all six
  metrics. Every causal model is better on CC. The only interval that includes 0 is causal ViT-L seed 2 on sAUC.
- **RQ1:** the statement made against SalFoM also holds against TMFI-Net.
- **With the costs in §2a:**
  - Offline FROST is more accurate than TMFI-Net and 9–11× faster per output frame.
  - A single causal ViT-L model is more accurate and also faster in measured time, though it needs 2.6× the
    operations.
  - Causal ViT-g is more accurate but slower.

## 3. The 2024–2026 challenges: completed (literature)

**Sources.** All four are peer-reviewed and were read in full:
- Moskalenko et al., *AIM 2024 Challenge on Video Saliency Prediction: Methods and Results*, ECCV 2024 Workshops,
  LNCS, pp. 178–194, doi:10.1007/978-3-031-91856-8_11. It was read in its arXiv version (2409.14827); the citation
  would be the LNCS version.
- Moskalenko et al., *NTIRE 2026 Challenge on Video Saliency Prediction: Methods and Results*, CVPR 2026 Workshops
  (CVF Open Access).
- Wang et al., *ViSAGE @ NTIRE 2026 Challenge on Video Saliency Prediction*, CVPR 2026 Workshops (the winner, team
  iLearn).
- Chaldaiopoulos et al., *PredJSal: Video Saliency via Predictive Self-Supervised Representations*, CVPR 2026
  Workshops (second place, team CVSP).

The thesis's source list had treated the CVPRW 2026 papers as arXiv-only; all three are in the official proceedings.
A Crossref search returned no record for them, so they would be cited from the CVF proceedings unless an IEEE Xplore
DOI turns up.

**No 2025 edition.** Neither the NTIRE 2025 proceedings (68 papers) nor the AIM 2025 proceedings (23 papers) contain a
saliency challenge.

**AIM 2024.**
- Dataset: AViMoS, 1,500 videos with sound, collected by crowdsourced mouse tracking with more than 70 viewers per
  video. 1,000 videos for training; 350 private test videos for ranking.
- Ranking: the mean rank over CC, SIM, NSS and AUC-J.

| Rank | Team | Approach | CC | SIM | NSS | AUC-J |
|---|---|---|---|---|---|---|
| 1 | CV_MM | pretrained UMT encoder, top-down integration of multi-level features | 0.774 | 0.635 | 3.464 | 0.894 |
| 2 | VistaHL | two branches: low-resolution clip and high-resolution current frame | 0.769 | 0.623 | 3.352 | 0.892 |
| 3 | PeRCeiVe Lab | SalFoM (UMT), entered by its authors' group | 0.766 | 0.610 | 3.422 | 0.857 |
| 4 | SJTU-MML | audio-visual network (audio spectrogram transformer) | 0.760 | 0.615 | 3.356 | 0.858 |
| 5 | MVP | TMFI-Net with a Swin-B encoder, pretrained on DHF1K | 0.749 | 0.587 | 3.404 | 0.838 |

**NTIRE 2026.**
- Dataset: 2,000 openly licensed videos, collected by crowdsourced mouse tracking from more than 5,000 participants.
  1,200 videos for training; 500 private test videos for ranking.
- Ranking: the mean rank over CC, SIM, AUC-J and NSS; a tie is broken by CC.

| Rank | Team | Approach | CC | SIM | AUC-J | NSS | Params |
|---|---|---|---|---|---|---|---|
| 1 | iLearn (ViSAGE) | InternVideo2 6B, LoRA after a frozen stage; two decoders averaged | 0.828 | 0.693 | 0.892 | 3.323 | 6.9 B |
| 2 | CVSP (PredJSal) | V-JEPA 2 ViT-g, fine-tuned in full; four seeds averaged | 0.827 | 0.664 | 0.898 | 3.416 | 4.2 B |
| 3 | ARK MMLAB | InternVideo2-1B, hierarchical decoder | 0.790 | 0.660 | 0.891 | 3.456 | 2.2 B |
| 4 | Vertex | TMFI-Net with an added bottom-up path | 0.796 | 0.664 | 0.886 | 3.154 | 534 M |
| 5 | AAM | DINOv3 with LoRA, CLIP text and Wav2CLIP audio, hyperbolic decoder | 0.748 | 0.579 | 0.815 | 3.100 | 425 M |
| 6 | SHU-MIIPLab | diffusion model on RGB and optical flow | 0.717 | 0.593 | 0.880 | 2.701 | 860 M |
| 7 | NTR | R(2+1)D-18 video stream with an image stream | 0.693 | 0.579 | 0.845 | 2.989 | 64 M |

**What the entries show, as related work.**
1. **The leading entries all adapt a large pretrained video encoder:** UMT (AIM 2024 winner, and SalFoM in third),
   InternVideo2 at 6 B with LoRA and at 1 B, and V-JEPA 2 ViT-g fine-tuned in full.
2. **No entry keeps its encoder frozen.** AAM freezes DINOv3 but adds LoRA; ViSAGE trains with a frozen encoder in a
   first stage only.
3. **Several top entries average multiple models.**
4. **TMFI-Net remains a common starting point:** MVP built on it in 2024 and Vertex in 2026.
5. **None of this is comparable with the thesis's results.** Both challenges use new mouse-tracking data and report
   no DHF1K results, while the thesis evaluates on DHF1K eye tracking.

So the entries can be discussed in related work, but cannot be compared with FROST.

**Draft text for Chapter 3 (not inserted).** A new section, "Video Saliency Challenges, 2024–2026":

> Two recent challenges compared video saliency models on new, larger datasets whose attention data were collected by
> crowdsourced mouse tracking rather than eye tracking. The AIM 2024 challenge [moskalenko2024aim] used AViMoS, 1,500
> videos with sound and more than 70 viewers each, and ranked seven final entries on 350 private test videos. The
> winning entry decoded the multi-level features of a pretrained UMT encoder, the third-placed entry was SalFoM,
> submitted by its authors' group, and the fifth extended TMFI-Net with a larger Video Swin encoder pretrained on DHF1K.
> The NTIRE 2026 challenge [moskalenko2026ntire] used 2,000 openly licensed videos with viewing data from more than
> 5,000 participants and ranked seven entries on 500 private test videos. Its first two entries tied in mean rank:
> ViSAGE [wang2026visage] adapts a six-billion-parameter InternVideo2 encoder with low-rank adaptation and averages two
> decoders, and PredJSal [chaldaiopoulos2026predjsal] fine-tunes the full V-JEPA 2 ViT-g encoder; an InternVideo2 model
> placed third and an extension of TMFI-Net fourth. In both challenges, the leading entries adapt large pretrained video
> encoders to the saliency data, several average multiple models, and none is described as keeping its encoder frozen throughout. Neither report
> gives DHF1K results, and the mouse-tracking data differ from the eye-tracking data of this thesis, so their scores
> cannot be compared with the results reported here.

## 4. PredJSal: the closest published work, and what it changes

**What it is.** PredJSal (CVPR 2026 Workshops) builds on V-JEPA 2 ViT-g, the encoder that FROST uses.
- It **fine-tunes the whole encoder** (learning rate 5×10⁻⁶), whereas FROST keeps it frozen.
- It adds a temporal-attention module and a 3D convolutional decoder that reads layers 10, 20, 30 and the last layer.
- It takes 16 frames at 256×256 and predicts the map of the last frame, sliding with a stride of 1. So the encoder
  runs **once per output frame**.
- It is motivated by predictive coding: "saliency … should correlate with the prediction errors produced by a
  predictive coding model". However, it uses only the encoder's features and does not test the predictor's error.
- On DHF1K it trained for 3 epochs on the 600 training videos and, according to its released training code (`train.py`, example DHF1K configuration), keeps the checkpoint with the best CC on DHF1K **val**; the paper does not say this.
- Code (MIT licence) and weights are public, but the weights are its four NTIRE models; **no DHF1K checkpoint is
  released.**

**Its DHF1K results.**
- Official **test** set, scored by the dataset authors: CC **0.606**, SIM 0.477, AUC-J 0.931, sAUC 0.758, NSS
  **3.538**. These are the best published test results, ahead of SalFoM's CC 0.569.
- Validation set, with its own evaluator, which follows TMFI-Net's code:

| DHF1K val | CC | NSS | SIM* | AUC-J* |
|---|---|---|---|---|
| PredJSal (its own evaluator; checkpoint chosen on val by its released code) | 0.610 | 3.572 | 0.474 | 0.934 |
| FROST ViT-g, 3-seed ensemble (this thesis's evaluator) | 0.6029 | 3.486 | 0.4574 | 0.9314 |
| FROST ViT-g, single model | 0.6003 | 3.457 | 0.4531 | 0.9308 |
| SalFoM (this thesis's evaluator) | 0.5639 | 3.326 | 0.4130 | 0.9243 |
| SalFoM, same maps, TMFI-Net's code (log §1) | 0.5642 | 3.327 | 0.4347 | 0.9271 |

\* On the same maps, TMFI-Net's code agrees with this evaluator on CC and NSS (differences of 0.0003 and 0.0004) but
gives SIM +0.022 and AUC-J +0.003 higher, so only CC and NSS can be compared across the two evaluators.

**Consequences.** These are proposed edits; none has been applied.
1. **A false statement in Chapter 3's research gap.** The gap says that encoders trained by feature prediction, such
   as V-JEPA, "have not been evaluated for this task in the peer-reviewed studies whose full texts could be
   consulted". PredJSal is such a study. Proposed rewording: PredJSal showed that a fine-tuned V-JEPA 2 reaches the best
   published DHF1K results; three things were not examined:
   - whether such an encoder is sufficient without adaptation;
   - at what cost per output frame;
   - whether its own predictor's error marks where people look.
2. **FROST is not the most accurate published DHF1K model.**
   - On CC and NSS, the comparable metrics, PredJSal's single model is ahead of FROST's ensemble by 0.007 CC and
     0.09 NSS on val, and ahead of the single model by 0.010 and 0.12.
   - This is across evaluators, unpaired, and with PredJSal's epoch chosen on val.
   - The claim therefore stays "more accurate than the re-scored baselines", which is your "better than SalFoM", plus
     TMFI-Net once tested.
   - PredJSal would join the "published, other evaluators" block of the DHF1K validation table.
3. **RQ1's "adapting the encoder was not needed" (Chapter 6) needs a qualifier.**
   - What the thesis tested: low-rank adaptation of ViT-L, which did not help.
   - What it did not test: full fine-tuning of ViT-g, which is what PredJSal does and reports slightly higher scores
     with.
   - Its decoder and evaluator differ from FROST's, so the comparison is not clean. Whether full fine-tuning helps
     the larger encoder stays open, as Future Work already says.
4. **RQ3 becomes stronger.** PredJSal runs its ViT-g once per output frame. By this thesis's count for that encoder at
   16×256², its encoder alone needs 5.09 TFLOPs per output frame, at least 15× the 0.328 of offline FROST ViT-g.
   This is derived rather than measured, and its decoder is not counted. Its authors report about 11 frames per second
   for one model on an A100.
5. **RQ2 gains a direct counterpoint.**
   - PredJSal grounds the use of V-JEPA 2 in the assumption that saliency follows prediction error. RQ2 tests that
     assumption on the predictor itself and finds the error anti-correlated with fixations.
   - This doesn't contradict PredJSal's accuracy, which comes from encoder features. It does qualify its motivation, so
     it belongs in the RQ2 discussion.
6. **Re-scoring PredJSal is not possible now.** No DHF1K checkpoint is public. Retraining would mean fine-tuning a
   1-billion-parameter encoder in full; its authors used a 64 GB A100, against the 24 GB A5000 here.

## 5. RQ1 and RQ3: proposed wording and the claim boundary

**RQ1.**
- **Now:** "Can a frozen self-supervised video encoder of the V-JEPA family, combined with a lightweight
  spatio-temporal decoder, predict human fixations in video more accurately than the closest foundation-model approach,
  SalFoM, when both are evaluated under an identical protocol?"
- **Proposed:** "Can a frozen self-supervised video encoder of the V-JEPA family, combined with a lightweight
  spatio-temporal decoder, predict human fixations in video more accurately than published video saliency models that
  are re-scored under an identical evaluation protocol?"

**RQ3.**
- **Now:** "How much computation does the approach need per output frame compared with SalFoM, and can that cost be
  reduced further without a loss of accuracy?"
- **Proposed:** "How much computation does the approach need per output frame compared with the re-scored models,
  and can that cost be reduced further without a loss of accuracy?"

**Answer to RQ1, unchanged in substance.** TMFI-Net was beaten under rule 17B (§2b), so the first of the two answers
fixed in advance applies:
- "Yes, against both re-scored models: SalFoM, a fine-tuned video foundation encoder, and TMFI-Net, a video
  transformer trained for the task. It is not the most accurate published model: PredJSal, which fine-tunes the same
  encoder in full, reports higher validation and test scores with its own evaluation code."
- The other answer, "More accurate than SalFoM; not shown against TMFI-Net", does not apply.
- One qualification carries over from 12C: the ViT-L single models are better than TMFI-Net but not better than
  SalFoM at its best blur.

**Claim boundary.**
- **Allowed:** more accurate than the re-scored models on DHF1K val under one evaluator with paired statistics, offline
  and under an identical causal protocol; cheaper per output frame than those models offline.
- **Not allowed:**
  - "state of the art";
  - any comparison with challenge entries or with numbers copied from other papers, beyond describing them;
  - cheaper in causal use;
  - cheaper than all published models. Light CNN models such as ViNet-S, at about 36 MB and over 1,000 frames per
    second by its authors' report, were not measured.

**Where "SalFoM" would become general.**
- Chapter 1: the motivation's first consideration (SalFoM and PredJSal both fine-tune and run once per frame), the
  problem statement and the objectives.
- Chapter 5: the section title "Comparison with SalFoM on DHF1K (RQ1)" becomes "Comparison with Published Models on
  DHF1K (RQ1)".
- The abstract, the conclusion's RQ1 and RQ3 paragraphs, and the contributions.

SalFoM stays named where the text is about SalFoM itself.

## 6. Decisions needed from you

1. ~~TMFI-Net's weights~~: resolved. The weights were obtained and 17B was run (§2b).
2. **The RQ1 and RQ3 wording** in §5.
3. **The thesis edits** in §2b, §3 and §4:
   - TMFI-Net as a second re-scored model:
     - its rows in the DHF1K table, as released and at σ 12;
     - its paired tests, offline and causal;
     - its cost in the cost table;
     - the RQ1 answer of §5;
     - Chapter 5's section title "Comparison with SalFoM on DHF1K (RQ1)" made general;
   - the challenge section;
   - PredJSal in §3.4 and in the DHF1K table;
   - the corrected research gap;
   - the qualified LoRA sentence;
   - the RQ2 and RQ3 discussion points;
   - four new references.

## 7. Files touched (outside the thesis, not committed)

- `research/log.md`: §17 rules (17:20), the 17A results, the provenance of the weights and the 17B results.
- `scripts/queue_17b.sh` (new): the 17B queue (maps, reproduction check, blur grid, paired tests).
- `runs/review/tmfi/`: the 17B scores (`tmfi_val_*.json`), `reproduction_check.txt`, `tmfi_best_sigma.txt` and the
  comparisons (`cmp_*_vs_tmfi*.json/.txt`).
- Outside the repository: the weights in `D:/Research/baselines/weights/tmfi/` and the maps in
  `D:/Research/baselines/tmfi_val/maps`.
- `scripts/tmfi_net.py` (new): FLOP count and the released test procedure. Smoke-tested with random weights on video
  0670 (241 maps, 40 s; scores not computed).
- `scripts/time_inference.py`: `tmfi` option.
- `runs/review/tmfi/`: `flops.json`, `timing.json`, `timing.log`.
- This report.
