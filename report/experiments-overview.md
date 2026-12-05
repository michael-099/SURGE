# FROST experiments: why each was run and what it found

> **Name.** Since 3 December 2026 the model is called **FROST** (saliency from a FROzen Self-supervised Transformer).
> The research log and the run folders use its former name, SURGE-D.

This file lists every experiment of the project: the research question it served, why it was run, and what it found.

- **Part 1** covers the experiments reported in the thesis (`Paper/msc-thesis/main.pdf`, 126 pages, version of
  5 December 2026), in the order of Chapter 5. Section (§), table and figure numbers refer to that PDF.
- **Part 2** covers the experiments recorded only in `research/log.md` (cited as "log §N"). They served questions
  outside the three research questions and are not reported in the thesis.

Every decision rule was written in the log before the runs it governed; where a rule decided something, its outcome is
given. Table A.6 of the thesis lists every use of the DHF1K validation set.

## The research questions (§1.4)

- **RQ1 (accuracy).** Can a frozen self-supervised video encoder of the V-JEPA family, combined with a lightweight
  spatio-temporal decoder, predict human fixations in video more accurately than published video saliency models that
  are re-scored under an identical evaluation protocol?
- **RQ2 (predictive surprise).** Does the prediction error of the encoder's pretrained latent predictor carry
  information about where people look, beyond that carried by simple appearance and motion cues?
- **RQ3 (cost).** How much computation does the approach need per output frame compared with the re-scored models, and
  can that cost be reduced further without a loss of accuracy?

**Data and terms.**
- **Holdout and test set.** Models were chosen on an internal holdout of 60 DHF1K training videos. The 100 official
  DHF1K validation videos serve as the test set and were scored only for the final comparisons.
- **CC decides.** CC is the deciding metric.
- **Outcomes of the three-seed rule.** An *effect* has a 95 % interval that excludes zero and a size of at least 0.003
  CC. *Equivalent* means the 90 % interval lies within ±0.003. Anything else is *inconclusive*: the data could not
  decide.

## Summary

| # | Experiment | Serves | Outcome |
|---|---|---|---|
| 1.1 | Validation of the evaluator | all | Reproduces the reference code (CC within 0.0003) |
| 1.2 | Choice of the encoder | RQ1 | V-JEPA 2 ViT-L chosen over V-JEPA 2.1 and UMT-L |
| 1.3 | Adapting the encoder with LoRA | RQ1 | Lower in all three seeds; the encoder stays frozen |
| 1.4 | A larger encoder, ViT-g | RQ1 | Passed its gate; more accurate than ViT-L |
| 1.5 | Re-scoring TMFI-Net | RQ1 | Reproduction passed (CC 0.5492 against the published 0.554) |
| 1.6 | Main comparison on DHF1K validation | RQ1 | Every FROST model above both baselines; ViT-g ensemble CC 0.603 |
| 1.7 | Checks: seeds, best blur, frozen UMT-L | RQ1 | Holds for ViT-g; single ViT-L models not reliably above SalFoM at its best blur |
| 1.8 | Causal control (identical protocol) | RQ1 | Still more accurate: +0.029 over SalFoM, +0.052 over TMFI-Net |
| 1.9 | Ensembles and output blur | RQ1 | Ensembles +0.007 and +0.003 CC; the blur is not critical |
| 1.10 | Training on all 600 videos | RQ1 (test submission) | No measurable gain; the 540-video models are kept |
| 1.11 | Official DHF1K test set | RQ1 | Maps prepared; scores pending |
| 1.12 | Qualitative examples | RQ1 | Typical failure: gaze on the speaker in conversations |
| 2.1 | Error maps as fixation cues | RQ2 | Anti-correlated with fixations; no surprise branch |
| 2.2 | Trained mask token and masked-tube readout | RQ2 | Same picture; the form of the query does not explain it |
| 2.3 | Incremental information | RQ2 | Adds about 0.06–0.07 bits per fixation, with a negative weight |
| 2.4 | What the error measures | RQ2 | Uses the past, but mostly tracks how unusual a region is |
| 2.5 | The error as a decoder input | RQ2 | The decoder learned to ignore it |
| 3.1 | Operations per output frame | RQ3 | About 1/9 of SalFoM's encoder, under 1/2 of TMFI-Net |
| 3.2 | Measured time | RQ3 | SalFoM 22–26×, TMFI-Net 9–11× the time per frame |
| 3.3 | Cost of causal prediction | RQ3 | The saving is lost |
| 3.4 | Cost against PredJSal (derived) | RQ3 | At least 15× fewer operations offline; much cheaper training |
| 3.5 | A sparser temporal stride | RQ3 | Half the cost; inconclusive, not adopted |
| 3.6 | Decoder state across windows | RQ3 | Half the cost; inconclusive, not adopted |
| 4.1–4.11 | Outside the research questions (Part 2) | — | Components, data size, other datasets, sound, a second encoder, an investigation |

---

## Part 1. Experiments reported in the thesis

### Foundation

#### 1.1 Validation of the evaluator (§5.2; log §1)
- **Why.** Every accuracy claim of RQ1 compares models scored by the thesis's own metric code. That code had to
  reproduce reference scores first.
- **What.** SalFoM's released DHF1K validation maps were scored by the thesis evaluator, by TMFI-Net's evaluation code
  and by a second, independent evaluator. Rule: agreement within 0.002 for CC and SIM, and within 0.01 for NSS and
  KLD.
- **Result.** Passed.
  - Against TMFI-Net's code: CC 0.5639 against 0.5642, NSS 3.3264 against 3.3268.
  - Against the second evaluator: CC, NSS, SIM and KLD agree per video to within 5 × 10⁻⁵.
  - Two deviations were found and corrected before any FROST model was scored: AUC-J's tie-breaking jitter and sAUC's
    negative sampling.
  - sAUC remains specific to this thesis.

### RQ1: accuracy

#### 1.2 Choice of the encoder (§5.3.1, Table 5.2, Fig. 5.1; log §2)
- **Why.** RQ1 concerns a frozen encoder of the V-JEPA family, and the proposal had chosen V-JEPA 2.1. The choice had
  to follow a rule. UMT-L, from the encoder family that SalFoM fine-tunes, was included for reference.
- **What.** Three frozen ViT-L encoders with the same decoder: seed 0, ten epochs, holdout CC. V-JEPA 2.1 would be kept
  if it came within 0.005 of the best.
- **Result.** V-JEPA 2 0.5782, V-JEPA 2.1 0.5692, UMT-L 0.5464, so **V-JEPA 2 was adopted**. All three peaked after
  two or three epochs and then overfitted, so the schedule was fixed at three epochs.

#### 1.3 Adapting the encoder with LoRA (§5.3.2; log §4)
- **Why.** RQ1 asks whether a *frozen* encoder suffices, and the obvious alternative is to adapt it. The proposal had
  planned low-rank adaptation (LoRA) as part of the main model.
- **What.** LoRA of rank 16 on the last 12 blocks of ViT-L, three seeds, each against the frozen model of the same
  seed. LoRA would be adopted only with a mean gain of at least +0.003 and a win in two of three seeds.
- **Result.** Lower in all three seeds (−0.0029, −0.0010, −0.0037; mean −0.0025), so **the encoder stays frozen**.
  Full fine-tuning was not tested.

#### 1.4 A larger encoder: ViT-g (§5.3.3; log §10B)
- **Why.** To learn whether a larger frozen encoder of the same family adds accuracy.
- **What.** V-JEPA 2 ViT-g with the recipe unchanged. Gate: seed-0 holdout CC of at least 0.5833, the ViT-L mean plus
  0.005.
- **Result.** 0.5866, so the gate was passed.
  - Higher than ViT-L in all three seeds.
  - On validation, +0.017 [+0.012, +0.022] CC as a single model.
  - Both sizes are reported: ViT-g as the more accurate model, ViT-L because its encoder has the size of SalFoM's.

#### 1.5 Re-scoring TMFI-Net (§5.4.1; log §17)
- **Why.** So that RQ1 does not rest on one baseline. TMFI-Net represents video transformers trained for the task, and
  its re-scoring had to reproduce its published result first.
- **What.** The authors' code and weights on all 60,273 validation frames. Rule: CC within 0.01 of the published
  0.554.
- **Result.** 0.5492, so the reproduction passed.

#### 1.6 Main comparison on DHF1K validation (§5.4.1, Tables 5.3 and 5.4, Fig. 5.2; log §5, §10B, §17B)
- **Why.** The direct test of RQ1.
- **What.** FROST (ViT-L and ViT-g, seed 0 and three-seed ensembles) against SalFoM and TMFI-Net as released. Same
  evaluator, same 100 videos, paired bootstrap. "Better" requires the 95 % interval of ΔCC to lie above zero.
- **Result.** Every FROST model is better than both baselines. The ViT-g ensemble:
  - reaches CC 0.6029, +0.039 [+0.029, +0.050] over SalFoM and +0.054 [+0.040, +0.068] over TMFI-Net;
  - is better on all six metrics;
  - has the higher CC on 79 of the 100 videos against SalFoM.

#### 1.7 Checks of the comparison (§5.4.1, Table 5.5; log §12A–12C)
- **Why.** To rule out three other explanations of 1.6: a lucky seed, a handicapped baseline, and freezing, rather than
  the encoder, as the cause of the gain.
- **What.**
  - (a) Seeds 1 and 2 scored on their own.
  - (b) Each baseline given the output blur that suits it best on the validation set itself, which is an upper bound
    for it.
  - (c) A frozen UMT-L with the FROST decoder, scored on validation.
- **Result.**
  - (a) Every seed beats both baselines as released.
  - (b) Against SalFoM at its best blur (σ 16), every ViT-g model and the ViT-L ensemble stay better: the ViT-g
    ensemble by +0.029 [+0.019, +0.039]. Single ViT-L models are not reliably better. Against TMFI-Net at its best
    blur (σ 12), every FROST model is better on all six metrics.
  - (c) The frozen UMT-L scores 0.545, 0.019 below SalFoM. The gain comes from the V-JEPA 2 encoder, not from freezing
    as such.

#### 1.8 Causal control: an identical protocol (§5.4.2, Table 5.6; log §12D)
- **Why.** Offline FROST uses frames on both sides of the frame it predicts, whereas SalFoM and TMFI-Net see only past
  frames. RQ1 asks for an identical protocol.
- **What.**
  - Causal FROST models, trained to predict the last frame of their window, three seeds per encoder.
  - They were scored with both baselines (at their best blur) on every tenth validation frame.
  - Primary test: the causal ViT-g ensemble against each baseline.
- **Result.**
  - The causal ViT-g ensemble is better by +0.029 [+0.019, +0.040] over SalFoM and +0.052 [+0.038, +0.066] over
    TMFI-Net, so **RQ1 holds under the identical protocol**.
  - Causal and offline ensembles do not differ measurably in CC (ViT-g: +0.0016 [−0.0015, +0.0046]).
  - With ViT-L, only the ensemble is reliably above SalFoM (+0.017).

#### 1.9 Ensembles and output blur (§5.4.3, Fig. 5.3, Table A.10; log §12G)
- **Why.** The reported results use ensembles and a tuned blur, so the effect of each had to be known.
- **Result.**
  - Ensembles raise CC by +0.0074 (ViT-L) and +0.0025 (ViT-g), both with intervals above zero, but lower sAUC
    slightly.
  - Holdout CC varies by at most 0.003 between σ 0 and σ 12, so the blur is not critical.

#### 1.10 Training on all 600 training videos (§5.4.1, Table A.9; log §11A)
- **Why.** To decide whether the official test-set maps should come from models that were also trained on the 60
  holdout videos.
- **What.** ViT-g, three seeds, trained on all 600 videos. Rule: these models replace the 540-video models only if the
  ensemble's ΔCC interval lies above zero.
- **Result.** +0.0015 [−0.0006, +0.0037], so they were **not adopted**. The test maps come from the 540-video
  ensemble.

#### 1.11 Official DHF1K test set (§5.4.1; log §8, §11B)
- **Why.** Validation results are not the benchmark's official footing.
- **What.** Maps for the 300 test videos from the ViT-g ensemble. A format check on five validation videos reproduced
  their CC to within 10⁻⁴.
- **Result.** The maps are prepared. The dataset authors compute the scores, and they were not available, so no
  test-set result is claimed.

#### 1.12 Qualitative examples (§5.4.4, Fig. 5.4)
- **Why.** To show what the differences look like, on videos chosen by a rule fixed before any map was seen.
- **Result.** On single frames, both models find the same targets. The characteristic failure is a conversation scene:
  gaze follows the person speaking, and FROST spreads its prediction over all the faces.

### RQ2: predictive surprise

#### 2.1 The prediction-error maps as fixation cues (§5.5.1, Table 5.7; log §3, §12F, §13C)
- **Why.** The project was founded on the hypothesis that the predictor's error marks where people look. This test
  decided whether the model would get a surprise branch.
- **What.**
  - Zero-shot error maps of the V-JEPA 2 predictor on the 60 holdout videos, at about 4 and 15 frames per second.
  - Compared with token atypicality, frame difference and the centre prior.
  - Rule: build the branch only if an error map beats both simple cues on NSS and gains information over the centre
    prior.
- **Result.** No. With the trained mask token, every error map has a negative NSS (raw surprise −0.665 at 4 fps),
  below both simple cues (token atypicality +0.454, frame difference +0.810). **No surprise branch was built**, and the
  model became FROST.

#### 2.2 The trained mask token and the masked-tube readout (§5.5.1, §5.5.3; log §13B, §13C)
- **Why.** To rule out two explanations of 2.1:
  - the model-loading library's predictor reads by default a mask token that pre-training never updated;
  - forecasting the second half of a clip is a query the predictor never saw in pre-training.
- **Result.** Neither explains the sign.
  - With the trained token, the scores become more negative.
  - The masked-tube error, a query shaped like pre-training, is the most negative map (NSS −0.958 at 4 fps).

#### 2.3 Incremental information (§5.5.2, Table 5.8; log §13B)
- **Why.** A map can score negatively just because it is low at the centre of the frame, where fixations concentrate.
  This asks RQ2 as posed: does the error add information *beyond* simple cues?
- **What.** A cross-fitted log-linear model of fixations with the centre prior, frame difference and token
  atypicality, fitted with and without the error, with a bootstrap over videos.
- **Result.** The error adds +0.069 [+0.035, +0.107] bits per fixation as raw surprise and +0.062 as the masked-tube
  error, about a fifth of what the two simple cues add. Its fitted weights are **negative**: people look *less* where
  the error is high.

#### 2.4 What the error measures (§5.5.3)
- **Why.** To understand the error before interpreting it.
- **What.** A diagnostic on eleven clips: the predictor was given another clip's past, and the error maps were
  correlated with the simple cues.
- **Result.** The predictor uses the clip's past: another clip's past raises the mean error from 0.644 to 0.731. But
  the error map correlates about 0.60 with token atypicality and about 0.62 with the error computed from a wrong past.
  It mostly reflects how unusual a region is.

#### 2.5 The error as an input to the decoder (§5.5.4, Table 4.2; log §14E)
- **Why.** 2.1 to 2.3 compare the error with fixations directly. Whether a decoder, which already sees the encoder's
  features, can use the error is a separate question.
- **What.**
  - The error enters each pyramid level through a zero-initialised modulation (ViT-g).
  - Rule: seed 0 must reach a holdout CC of at least 0.5896 before more seeds run.
  - Controls: the same model scored with error maps rotated by 180° and with zero maps.
- **Result.** 0.5857, below FROST's 0.5866, so the screen failed. With its own, rotated or zero maps the model scores
  the same (0.5857, 0.5856, 0.5856): **the decoder learned to ignore the error**. Not adopted.

### RQ3: cost

#### 3.1 Operations per output frame (§5.6.1, Table 5.9; log §17A)
- **Why.** The first half of RQ3: the computation per output frame, compared with the re-scored models.
- **Result.** Offline FROST needs 0.114 (ViT-L) and 0.328 (ViT-g) TFLOPs per output frame, because one forward pass
  serves 16 frames. SalFoM's encoder alone needs 2.87, about 9 times FROST ViT-g; TMFI-Net needs 0.715, 2.2 times.

#### 3.2 Measured time (§5.6.1, Table 5.10; log §13D, §17A)
- **Why.** Operation counts ignore memory traffic and implementation. A rule fixed before the timing made the
  efficiency claim depend on each baseline needing at least twice FROST ViT-g's time per output frame.
- **Result.** SalFoM needed 22 to 26 times and TMFI-Net 9.0 to 11.2 times the time of offline FROST ViT-g, so **the
  criterion holds**. On one RTX A5000, offline FROST ViT-g runs at about 97 frames per second (batch 1).

#### 3.3 The cost of causal prediction (§5.6.1)
- **Why.** The causal model of 1.8 needs one forward pass per output frame, so its cost had to be stated.
- **Result.** **The saving is lost.** Causal ViT-g needs 5.26 TFLOPs per frame: nearly twice SalFoM's encoder, and
  7.3 times TMFI-Net's operations.

#### 3.4 Cost against PredJSal (§5.6.2, Table 5.11)
- **Why.** PredJSal fine-tunes the same ViT-g encoder and reports higher accuracy, so what that accuracy costs places
  FROST. Its code was not run, so the comparison is derived from its paper. It was not among the criteria fixed in
  advance.
- **Result.**
  - **Inference (offline).** PredJSal's encoder alone needs at least 15.5 times FROST's operations per output frame.
  - **Training.** FROST trains 7.39 M parameters in about 31 minutes within 10 GB of memory. PredJSal fine-tunes about
    a billion parameters on a 64 GB A100: about 6 hours on DHF1K, estimated from its reported training rate.
  - **Storage.** PredJSal stores 4,229 MB per model, against 29.6 MB for a FROST decoder.
  - **Causally**, the operations are about the same.

#### 3.5 A sparser temporal stride (§5.6.3, Table 5.13; log §4, §12E)
- **Why.** The second half of RQ3: can the cost be cut without a loss of accuracy? Sampling every fourth frame instead
  of every second halves the forward passes per output frame.
- **Result.** +0.0029 [−0.0009, +0.0068] holdout CC (ViT-L, three seeds): **inconclusive**, so it was not adopted.
  Its 90 % interval excludes a loss of 0.003.

#### 3.6 Decoder state across windows (§5.6.4, Tables 5.12 and 5.13, Fig. 5.5; log §16)
- **Why.** The other way to halve the cost: windows that do not overlap, with a state carried from one window to the
  next, so that early positions keep their context.
- **Result.** +0.0044 [−0.0009, +0.0098] against FROST: **inconclusive**, so it was not adopted. Within the same
  training runs it beat the standard decoder by +0.0051 [+0.0022, +0.0083].

---

## Part 2. Experiments outside the three research questions (research log only)

These experiments served questions that the project pursued along the way: the decoder's components, the amount of
training data, other datasets, sound, and a new architecture. The final thesis does not ask these questions. Their
rules and results are in the log, and none of them is cited as a thesis result.

#### 4.1 Decoder components (log §4, §12E)
- **Why.** To learn which parts of the decoder matter when the encoder is frozen.
- **Result.** Three seeds each.
  - Removing the centre prior or the auxiliary heads is **equivalent** to keeping them (within ±0.003 CC).
  - Co-training on SALICON images is **inconclusive** (+0.0009).
  - The fourth factor, a stride of four, entered the thesis as 3.5.

#### 4.2 32-frame clips (log §11C)
- **Why.** To learn whether a longer temporal context helps.
- **Result.** Holdout CC 0.5902 against a gate of 0.5904, so it was **not adopted**. It was still rising at its last
  epoch.

#### 4.3 Learning curve (log §13A)
- **Why.** To test whether the decoder is limited by the amount of training data.
- **Result.** With 135, 270 and 540 videos, holdout CC was 0.5645, 0.5729 and 0.5783 (ViT-L, three seeds).
  - 135 against 270 is an effect.
  - The primary comparison, 270 against 540, is **inconclusive**: −0.0054 [−0.0112, +0.0011].

#### 4.4 UCF Sports (log §5, §10A, §11E)
- **Why.** Transfer to a second eye-tracking dataset, of sports videos.
- **Result.** Zero-shot, CC 0.608. Fine-tuned, CC 0.725 with ViT-L and 0.735 with the ViT-g ensemble: above SalFoM's
  published 0.631, level with ViNet-A (0.734) and below ViNet-E (0.744).

#### 4.5 The STAViS audio-visual datasets, without sound (log §7, §10A, §11E)
- **Why.** Transfer to six free-viewing datasets (DIEM, Coutrot1, Coutrot2, ETMD, AVAD, SumMe), and a comparison
  with models that also hear the soundtrack.
- **Result.** Without sound, the ViT-g ensemble's CC compares with the best verified published results as follows:
  - higher on DIEM, Coutrot1, ETMD and SumMe;
  - a tie on AVAD;
  - lower on Coutrot2, where gaze follows the speaker.

  The margins lie within the disagreement between papers.

#### 4.6 Hollywood-2 with open gaze recordings (log §9, §10A, §11E)
- **Why.** Gaze recorded during an action-recognition task. The open recordings of Vig, Dorr and Cox were used because
  the standard ground truth was unavailable, so the results are not comparable with published ones.
- **Result.** CC 0.632 zero-shot and 0.680 fine-tuned with ViT-L, and 0.688 with ViT-g. Ensembles raise CC but lower
  NSS and SIM.

#### 4.7 Audio fusion (log §11D)
- **Why.** To learn whether the soundtrack closes the gap on Coutrot2 and AVAD.
- **Result.** **No dataset improved.** On Coutrot2 the model did use the sound (another video's soundtrack cost 0.018
  CC), but it gained nothing over the visual model.

#### 4.8 Speaker-aware branch (log §14B)
- **Why.** To give the model a cue for who is speaking, its main failure in conversation scenes.
- **Result.** **Dropped before any training run.** At the datasets' 256 × 340 pixels, faces are 12 to 15 pixels wide,
  and an off-the-shelf speaker detector found speech in 1 % of face-frames.

#### 4.9 A second frozen encoder (log §14A, §14D)
- **Why.** An attempt at a new architecture: FROST ViT-g plus the features of a second frozen encoder, DINOv2-L or
  UMT-L.
- **Result.** Gains of +0.004 to +0.005 CC, positive in every seed but not established. UMT-L over six seeds gave
  +0.0038 [−0.0009, +0.0093], so it was **not adopted**.

#### 4.10 Sound-source maps (log §14F)
- **Why.** A route for sound that needs no face detection: maps of where the sound comes from (EZ-VSL).
- **Result.** On Coutrot2, +0.0017 CC over the visual model, and most of it remained with another video's soundtrack,
  so the maps were **not adopted**.

#### 4.11 Systematic investigation of FROST ViT-g (log §15; `report/investigation.md`)
- **Why.** An independent analysis of the final model, starting from a reproduced baseline: its behaviour, its
  limitations and the research gaps they point to.
- **Result.** Six limitations were measured:
  - positions without past frames are poor (position 0: −0.077 CC against position 8), which led to the decoder state
    of 3.6;
  - input resolution limits accuracy (384²: +0.009 CC, at 2.77 times the encoder's operations);
  - the model is tuned to one frame rate and one input size;
  - speakers are under-weighted in scenes with several faces;
  - the decoder is limited by its training data;
  - transfer to other datasets is limited by their content.

  Three components proved worth keeping: a non-linear decoder (+0.072 over a linear readout), temporal convolutions
  (+0.023) and temporal input (+0.057 over a static model).
