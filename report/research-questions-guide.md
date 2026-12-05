# The three research questions of the FROST thesis: a study guide

> **Name.** Since 3 December 2026 the model is called **FROST** (saliency from a FROzen Self-supervised Transformer). This document uses the new name; the research log and the run folders keep the former name, SURGE-D.

This guide teaches the reasoning behind each research question (RQ) of the thesis: what each question means, how the
thesis tries to answer it, how each experiment produces evidence, and how strong that evidence is. It is based on the
thesis, `Paper/msc-thesis/main.pdf` (125 pages, the version of 5 December 2026). Section (§), table, figure, equation
(Eq.) and algorithm numbers refer to that PDF. Where the thesis does not address something, the guide says so.
An earlier version of this guide described five research questions. Design factors, transfer to other datasets and
sound are no longer research questions; their results are in `research/log.md`.

**How to read it.** Part 0 explains the task, the model, the data, the metrics and the decision rules. Every question
depends on them, so read it first. Parts 1 to 3 take one research question each. Part 4 shows how the questions
connect. Part 5 lets you test yourself.

**Labels for the strength of evidence** (used in every critical examination):

| Label | Meaning |
|---|---|
| **Demonstrated** | Shown by a test whose rule was written before the experiment, with an interval that excludes zero or that establishes equivalence, or shown by a direct measurement |
| **Suggested** | Consistent evidence that did not meet its rule, or that is descriptive, rests on one seed, or was added after the result |
| **Claimed** | An interpretation the thesis offers to explain its results; the guide judges how well the evidence supports it |
| **Unproven** | Not tested, or explicitly left open by the thesis |

Passages marked *Hypothetical example* illustrate a concept. They are not results of the thesis.

---

## Contents

- [Part 0. The toolkit you need before the questions](#part-0-the-toolkit-you-need-before-the-questions)
- [Part 1. RQ1: Is the frozen-encoder model more accurate than re-scored published models?](#part-1-rq1-is-the-frozen-encoder-model-more-accurate-than-re-scored-published-models)
- [Part 2. RQ2: Does the predictor's error show where people look?](#part-2-rq2-does-the-predictors-error-show-where-people-look)
- [Part 3. RQ3: What does it cost, and can the cost be cut further?](#part-3-rq3-what-does-it-cost-and-can-the-cost-be-cut-further)
- [Part 4. How the three questions fit together](#part-4-how-the-three-questions-fit-together)
- [Part 5. Check your understanding](#part-5-check-your-understanding)

---

## Part 0. The toolkit you need before the questions

### 0.1 The task (§4.2)

When people watch a video in an eye-tracking experiment, the tracker records where each observer looks in every frame.
Video saliency prediction asks a model to predict, for each frame, where those gaze points will fall.

For each frame *n*, a dataset provides two things:
- a binary **fixation map** *F_n*, which marks the pixels that some observer fixated;
- a continuous **fixation density** *Y_n*, which is the same fixations blurred with a Gaussian.

The model must output a **probability distribution** over pixels: non-negative values that sum to one (Eq. 4.1). The
thesis treats saliency as a distribution, not as an arbitrary "importance" score, because this makes the training loss
and several metrics well defined. It follows Kümmerer et al. in this.

> *Hypothetical example.* Seventeen observers (the number in DHF1K) watch a dog running along a beach. Most fixations
> land on the dog, and a few on a person throwing a ball. A good prediction puts most of its probability on the dog,
> some on the person and almost none on the sand.

### 0.2 The model, FROST (§4.4, Fig. 4.1)

Think of FROST as two parts. The first is a large, already trained "eye" that is never changed. The second is a
small "interpreter" that is trained to turn what the eye sees into a saliency map.

**The frozen encoder (§4.4.1).** The "eye" is a V-JEPA 2 video transformer.
- **How V-JEPA learns.** V-JEPA is trained without labels. Parts of a clip are hidden, and a separate **predictor**
  network learns to predict the internal representations of the hidden parts, not their pixels, from the visible
  parts (Eq. 2.1, §2.3.4). The predictor is kept with the released model, and RQ2 uses it.
- **Frozen.** The encoder's weights are never updated, and no gradient flows into it.
- **Two sizes.** ViT-L has 303.9 million parameters and ViT-g has 1,012.2 million.
- **Tokens.** A clip of 16 frames at 256×256 pixels becomes 8×16×16 = 2,048 tokens. Each token covers 2 frames of
  16×16 pixels, a block called a *tubelet*.

**The trained decoder.**
- **Four taps.** The decoder reads four intermediate layers of the encoder: blocks 6, 12, 18 and 24 of ViT-L, or 10,
  20, 30 and 40 of ViT-g. Several levels are read because dense prediction tasks benefit from features at several
  levels of abstraction.
- **Feature pyramid (Eq. 4.3).** The four taps become feature maps at 64×64, 32×32 and twice 16×16 resolution.
- **Top-down (2+1)D decoder (Eqs. 4.4–4.5).** The decoder refines the maps from coarse to fine. Each block applies a
  convolution within each frame, then a convolution across time. Splitting a 3D convolution this way mixes space and
  time more cheaply.
- **Deep supervision.** Two auxiliary heads, at coarser levels, are trained on the same targets. They are dropped at
  inference.
- **Centre prior (Eq. 4.6).** People tend to look at the centre of the screen. A learned mixture of eight Gaussians
  (41 parameters), the same for every input, adds this bias.
- **Output (Eq. 4.7).** A softmax over the 64×64 positions turns each frame's scores into a probability distribution.

Only the decoder and the prior are trained: 6.99 million parameters with ViT-L and 7.39 million with ViT-g.

**Windows and time (§4.2).** The model reads 16 frames, sampling every second frame. That is about one second of video
at 30 frames per second. Positions are numbered from 0. It predicts maps for all 16 sampled positions, but only the
central 8 (Eq. 4.2) are used for training; at inference they serve the 16 original frames from n₄ to n₁₂ − 1 (§4.7).
Every central prediction has at least about 0.27 s of context on each side. This makes the model **non-causal**: the
map of a frame depends on frames that come after it. A **causal variant**, trained as a control, predicts each frame
from the 16 sampled frames that end at it.

**Inference (§4.7, Algorithm 4.1).** Windows advance by 16 original frames, so their central positions tile the video
without gaps. One forward pass therefore yields usable maps for 16 original frames. Each map is then:
1. interpolated in time between sampled frames (the last frame of a window lies between positions 11 and 12, so it
   takes the mean of their two maps);
2. upsampled to the native resolution;
3. blurred with a Gaussian of width σ, which is chosen on the holdout (§0.3);
4. normalised to sum to one.

**Training (§4.6).** The loss (Eq. 4.17) combines three terms, plus the same terms for the auxiliary heads:
- the Kullback–Leibler divergence from the ground-truth density;
- one minus the correlation coefficient;
- a small normalised-scanpath-saliency term.

Each model trains for three epochs, and the best epoch is chosen on the holdout.

**The name.** FROST stands for *saliency from a FROzen Self-supervised Transformer* (§4.4). The research log uses the project's working name,
SURGE-D, which referred to the original design: there, the predictor's error
was to modulate the decoder. That branch did not meet its condition, and that history is RQ2.

### 0.3 Data: where models are chosen and where they are tested (§4.1, §4.3, Table 4.3)

The thesis keeps three kinds of data apart:
1. **Training data.** For DHF1K, 540 of the 600 official training videos.
2. **Holdout.** The other 60 training videos. All model selection happens here: the best epoch, the output blur and
   every design decision.
3. **Test data.** The official test annotations of DHF1K are withheld, so its 100-video official validation set serves
   as the test set. Each reported model is scored on it once, after all of that model's settings are fixed; the baselines are
   also scored at several blurs. Table A.6 lists every use of this set.

Predictions for the 300 official test videos were produced, but their scores were not available when the thesis was
written, so no test-set result is claimed (§5.4.1).

All results of the thesis are on DHF1K. Other datasets were used in the project but are recorded only in the log (§1.7).

### 0.4 The metrics (§4.8.1)

Every metric is computed per frame at the native resolution, then averaged within each video and then over videos. The
video is the unit of analysis.

| Metric | Question it asks | Better | What to keep in mind |
|---|---|---|---|
| **CC** (correlation coefficient) | Does the predicted map rise and fall where the true density does? | higher | The metric of every decision rule. It is the Pearson correlation between the two maps. |
| **NSS** (normalised scanpath saliency) | How high is the predicted map at the fixated pixels, in standard deviations above its mean? | higher | NSS 3.4 means fixated pixels lie 3.4 standard deviations above the map's average. A **negative** NSS means people looked where the map is *below* average. |
| **SIM** (similarity) | How much do the two distributions overlap? | higher | A histogram intersection; 1 means identical. |
| **KLD** (Kullback–Leibler divergence) | How much information is lost when the prediction stands in for the truth? | lower | Punishes near-zero probability where people look. |
| **AUC-J** (AUC-Judd) | If pixels are ranked by predicted saliency, are fixated pixels ranked above the rest? | higher | 0.5 is chance and 1 is perfect. |
| **sAUC** (shuffled AUC) | The same, but the "negatives" are fixations from *other* videos | higher | Does not reward simply predicting the centre. Its sampling is specific to the thesis, so it is compared only within the thesis. |

RQ2 also uses **information gain** in bits per fixation (Eq. 4.10).

**How far the evaluator was checked (§5.2).**
- CC and NSS were checked against reference code.
- CC, NSS, SIM and KLD agreed per video with a second, independently written evaluator, and AUC-J agreed in the mean.
- sAUC differed by 0.0023 between the two, because its negatives are drawn at random, and is not covered by the check.

> *Hypothetical example: the scale of CC differences.* The square of a correlation is roughly the share of variation
> that one map explains in the other. A CC of 0.564 corresponds to about 32 % and a CC of 0.603 to about 36 %, so a
> gain of 0.039 CC captures roughly a seventh more of the pattern of where gaze concentrates. This reading is
> approximate, because CC is averaged over frames, but it shows that differences of a few hundredths are substantial
> and differences of a few thousandths are small.

> *Hypothetical example: bits per fixation.* An information gain of 0.33 bits per fixation means that, in geometric
> mean, the model gives the fixated location 2^0.33 ≈ 1.26 times the probability that the baseline gives it, that is
> 26 % more. A gain of 0.07 bits means about 5 % more.

The thesis does not measure an inter-observer ceiling on DHF1K. It therefore does not say how far these scores are from
the best that can be achieved.

### 0.5 How the thesis decides (§4.1, §4.8.4, Tables 4.1 and 4.2)

**Rules written in advance.** For each uncertain component, a decision rule was written into a dated research log
before the experiment and applied unchanged afterwards. A rule states what is measured, on which data, and which
threshold decides the outcome. This guards against two familiar sources of optimism: choosing among variants after
seeing the test results, and moving a threshold after seeing which side of it a result falls on.

**When each rule was written (Table 4.1).** Be ready to answer this in a defence:

| Mark | Written | Already known at that time |
|---|---|---|
| none | before or during the main evaluation, before the runs it governs | depends on the rule |
| † | 10–11 November 2026 (seeds, blur, causal control, three-seed ablations) | the main results, including the lead over SalFoM |
| ‡ | 11 November 2026 (incremental information, measured time) | the main results and the first surprise result |
| § | 26 November 2026 (TMFI-Net) | every FROST result; no TMFI-Net map, count or time existed yet |

The two components tested after the main evaluation have their own table (Table 4.2). Corrections and deviations are
listed in §B.2.

**Choices without a rule.** The decoder architecture, the tapped layers, the loss weights, the squashing of the input
and the learning rates were fixed without a test (§4.1).

**The paired bootstrap over videos (§4.8.4).** To compare two models on the same videos, the thesis computes the
difference on each video. It then resamples the videos with replacement 10,000 times and recomputes the mean
difference each time. The middle 95 % of these means is the **95 % interval**. A model is called better only if this
interval excludes zero. Videos are resampled rather than frames because frames of the same video are strongly
correlated.

> *Hypothetical example.* Model A beats model B by 0.04 CC on average over 100 videos, but loses on 30 of them.
> Resampling asks: had a different set of 100 videos been drawn from the same population, how different might the
> average be? If nearly all resampled averages are above zero, the advantage is not an accident of which videos
> happened to be in the test set.

**Seeds.** Training the same model again with another random seed changes holdout CC by about 0.003 (§4.1, "Unit of
analysis"). A single-run difference smaller than this could be luck. Tests with three seeds use a **two-level
bootstrap**, which resamples first the seeds and then the videos (§4.8.4). With three seeds, its intervals are
approximate.

**The three-seed rule (Table 4.1, "Ablations, three seeds").** It has three possible outcomes, with a margin of
0.003 CC:
- **Effect:** the 95 % interval excludes zero *and* the mean difference is at least 0.003.
- **Equivalence:** the 90 % interval lies entirely within ±0.003.
- **Inconclusive:** neither of the above. "Inconclusive" does not mean "no effect".

**Screens.** The two components of Table 4.2 were first run with one seed. They received further seeds only if they
passed a threshold.

**Published numbers.** Results copied from other papers were computed with other evaluation code. They cannot enter a
paired test, so they are context only, and no research question is answered from them (§4.8.4).

---

## Part 1. RQ1: Is the frozen-encoder model more accurate than re-scored published models?

### 1.1 The question

> **RQ1.** Can a frozen self-supervised video encoder of the V-JEPA family, combined with a lightweight
> spatio-temporal decoder, predict human fixations in video more accurately than published video saliency models that
> are re-scored under an identical evaluation protocol? (§1.4)

**In plain words.** Take a large video model that learned about video on its own, leave it untouched, and train only a
small add-on to read saliency out of it. Is it better than published models when all are scored in exactly the same
way?

**Why it matters (§1.2).**
- **Practical.** Fine-tuning a very large encoder on few videos risks overfitting, and running it once per frame makes
  inference expensive. A frozen encoder with a decoder that predicts many frames at once avoids both, *if* its
  features are good enough.
- **Scientific.** It tests whether features learned without labels, by predicting features, capture what draws gaze.
  PredJSal showed that V-JEPA 2 works for saliency when it is *fine-tuned in full*. Whether it works *without*
  adaptation had not been examined (§3.7).
- **Methodological.** Published comparisons usually copy numbers computed with different code and give no
  uncertainty. Numbers for one model differ between papers by up to 0.03 CC (§3.7).

**The two re-scored baselines (§4.8.2).**

| | SalFoM | TMFI-Net |
|---|---|---|
| Represents | fine-tuned video foundation encoders | video transformers trained for the task |
| Input | 16 consecutive frames, 224×224 | 32 frames, 224×384 |
| Output | one map per pass, for the last frame | one map per pass, for the last frame |
| Validation CC, released / best blur | 0.5639 / 0.5741 (σ 16) | 0.5492 / 0.5516 (σ 12) |
| Role | the stronger and closest baseline | added so that the claim does not rest on one model |
| Added | from the start | 26 November 2026, after the SalFoM results |

**Assumptions.**
1. The DHF1K validation set can serve as the test set, provided no reported model or setting is selected on it (§4.1).
2. The six metrics, with CC deciding, capture "predicting human fixations".
3. The re-scored maps represent the published models (checked for TMFI-Net by a rule; see 1.6 for SalFoM).
4. "Identical protocol" means identical *evaluation*: the same videos, frames, evaluator and access to past frames
   only. It does not mean identical training.

### 1.2 How the thesis approaches it

Build a simple model, fix it by three decisions taken on the holdout (§5.3), compare it with both baselines on the same
videos with the same evaluator (§5.4.1), then challenge the comparison: seeds, blur, encoder and future frames.

### 1.3 The experiments

#### Experiment 1.0: Checking the evaluator (§5.2)

- **Objective.** Make sure the thesis's metric code reproduces reference scores.
- **Rule.** Agreement within 0.002 for CC and SIM, and within 0.01 for NSS and KLD.
- **Results.** On SalFoM's maps, CC 0.5639 against a reference of 0.5642, and NSS 3.3264 against 3.3268. SIM, KLD and
  AUC-J of that reference code use other normalisations. Against a second evaluator, CC, NSS, SIM and KLD agreed per
  video to within 5×10⁻⁵, and AUC-J agreed in the mean. Two deviations were found and corrected before any FROST
  model was scored.
- **Not covered.** sAUC, whose negatives are drawn by a procedure specific to the thesis. It is compared only within
  the thesis.

#### Experiment 1.1: Three decisions that fixed the model (§5.3)

1. **Which encoder? (§5.3.1, Table 5.2, Fig. 5.1)** Three frozen ViT-L encoders with the same decoder, seed 0, ten
   epochs. Holdout CC: V-JEPA 2 0.5782, V-JEPA 2.1 0.5692, UMT-L 0.5464. V-JEPA 2.1, the proposal's choice, would
   have been kept if within 0.005 of the winner; it was 0.009 lower. All three overfit after two or three epochs, so
   the schedule was shortened to three.
2. **Adapt it? (§5.3.2)** LoRA on ViT-L lost to the frozen model in all three seeds (mean −0.0025 CC). The rule
   rejected it. Full fine-tuning was not tested.
3. **How large? (§5.3.3)** ViT-g had to reach 0.5833 on the holdout and reached 0.5866. It was higher than ViT-L in all
   three seeds (0.5866, 0.5867, 0.5829 against 0.5772, 0.5801, 0.5776).

Both sizes are reported: ViT-g as the more accurate model, ViT-L because its encoder has the size of SalFoM's.

#### Experiment 1.2: Is the TMFI-Net re-scoring valid? (§5.4.1)

- **Rule (§).** If the re-scored CC differs from the published 0.554 by more than 0.01, explain the gap before reading
  any comparison.
- **Result.** 0.5492, a difference of 0.0048: passed. NSS is 3.177 against 3.201. SIM is lower by about as much as the
  two evaluators differ on SalFoM's maps.

#### Experiment 1.3: The main comparison (§5.4.1, Tables 5.3 and 5.4, Fig. 5.2)

- **Setup.** 100 DHF1K validation videos, 60,273 frames; each encoder as a single model (seed 0) and as a three-seed
  ensemble.
- **Rule.** The 95 % interval of ΔCC must lie above zero.

| Model | CC | ΔCC against SalFoM | ΔCC against TMFI-Net |
|---|---|---|---|
| ViT-L single | 0.5836 | +0.020 [+0.009, +0.031] | +0.034 [+0.021, +0.049] |
| ViT-L ensemble | 0.5910 | +0.027 [+0.017, +0.038] | +0.042 [+0.029, +0.056] |
| ViT-g single | 0.6003 | +0.036 [+0.026, +0.048] | +0.051 [+0.037, +0.066] |
| ViT-g ensemble | 0.6029 | +0.039 [+0.029, +0.050] | +0.054 [+0.040, +0.068] |

- **All six metrics.** The ViT-g models and the ViT-L ensemble beat SalFoM on all six; the single ViT-L model on five
  (not NSS).
- **Per video.** The ViT-g ensemble has the higher CC on 79 of 100 videos against SalFoM and on 81 against TMFI-Net with its best blur.

#### Experiment 1.4: Checks of the comparison (§5.4.1, Table 5.5)

1. **A lucky seed?** No. Every seed of both encoders beats both baselines as released. Note that the reported seed 0
   is the best of the three ViT-g seeds (0.6003, against a mean of 0.5969).
2. **A handicapped baseline?** Each baseline also gets the blur that suits it best *on the test set*, which favours it.
   - Against **SalFoM** (σ 16), every ViT-g model and the ViT-L ensemble remain better; the ViT-g ensemble by +0.029
     [+0.019, +0.039]. Single ViT-L models are not reliably better: two of three intervals include zero.
   - Against **TMFI-Net** (σ 12), *every* FROST model is better, on all six metrics: by 0.029 to 0.036 CC for single
     ViT-L models, 0.043 to 0.049 for single ViT-g models, and 0.039 and 0.051 for the ensembles.
3. **Freezing or the encoder?** A frozen UMT-L with the same decoder scores 0.545: 0.019 below SalFoM and 0.039 below
   V-JEPA 2 ViT-L. Freezing as such does not explain the gain. (One seed, 224×224 input, ten epochs.)

#### Experiment 1.5: The causal control (§5.4.2, Table 5.6)

- **Objective.** Both baselines see only past frames; offline FROST also sees later ones. Remove that difference.
- **Setup.** A causal FROST, three seeds per encoder, scored on every tenth frame (6,076 frames), with the baselines
  on the same frames and at their best blur.
- **Rule.** The interval of ΔCC between the causal three-seed ensemble and the baseline at its best blur must lie above
  zero. The primary test for TMFI-Net is the ViT-g ensemble.

| Causal model | ΔCC against SalFoM, best blur | ΔCC against TMFI-Net, best blur |
|---|---|---|
| ViT-g ensemble (CC 0.6021) | **+0.029 [+0.019, +0.040]** | **+0.052 [+0.038, +0.066]** |
| ViT-g single seeds | +0.018 to +0.025, all above zero | +0.041 to +0.047, all above zero |
| ViT-L ensemble (CC 0.5900) | +0.017 [+0.007, +0.028] | +0.040 [+0.027, +0.054] |
| ViT-L single seeds | +0.004 to +0.011, only seed 0 above zero | +0.026 to +0.034, all above zero |

- **Causal against offline.** Ensembles differ by +0.0016 [−0.0015, +0.0046] (ViT-g) and +0.0012 [−0.0022, +0.0047]
  (ViT-L): no measurable difference in CC. Equivalence was not tested.
- **What it means for RQ1.** This is the comparison the thesis calls "under an identical protocol".

#### Experiment 1.6: The official test set (§5.4.1)

Maps for the 300 test videos were produced with the ViT-g ensemble. The dataset authors compute the scores, and they
were not available. **No test-set result is claimed.**

### 1.4 The answer (§6.1)

**Yes, against both re-scored models, with the larger encoder.** With ViT-L, every model beats TMFI-Net, but only the
ensemble reliably beats SalFoM. All of this holds on the validation set.

### 1.5 What the thesis does *not* claim: PredJSal and the challenges (§3.4, §3.5)

- **PredJSal** (CVPR 2026 workshops) fine-tunes the same V-JEPA 2 ViT-g encoder in full. It reports a validation CC of
  0.610 and an NSS of 3.572, above FROST's 0.603 and 3.486. That difference crosses evaluation code, and it may favour PredJSal:
  its released training code keeps the checkpoint with the highest CC on a validation folder, which its example DHF1K configuration sets to the DHF1K validation set (the paper does not say how the checkpoint was chosen). It cannot be tested, because no DHF1K-trained weights are public.
- **So FROST is not shown to be the most accurate published model.** Never say "state of the art". Say "more accurate
  than the two re-scored published models".
- **The distinct contributions against PredJSal:** the encoder is frozen, one pass predicts sixteen frames, the
  comparison is paired and re-scored, and the predictor's error is tested directly.
- **What FROST does have over PredJSal: cost (§5.6.2, Table 5.11).** Same encoder on the same 16 × 256² clip, but
  PredJSal fine-tunes it and runs it once per output frame. By a derived count, PredJSal's encoder alone needs at least
  15× the operations per output frame of offline FROST ViT-g (5.09 against 0.328 TFLOPs). FROST trains 7.39 M
  parameters (0.7 %) in about 31 min within 10 GB. PredJSal fine-tunes about 1 B on a 64 GB A100: about 6 h on DHF1K,
  estimated from its reported 2.9 it/s. It stores 4,229 MB per model, against FROST's 29.6 MB plus the unchanged
  encoder. Say "by a derived count" and "offline": PredJSal was not run, and causally the two need about the same
  operations.
- **The video saliency challenges of 2024 and 2026** are discussed in §3.5. They use their own data and evaluation, so
  their scores are not comparable with the thesis's.

### 1.6 Critical examination

**What remains unequal.**
- **Encoder size.** ViT-g has more than three times as many encoder parameters as SalFoM. At equal size (ViT-L), only
  the ensemble is reliably better than SalFoM, and it uses three models against one.
- **Training.** Input resolution, training data and schedules differ.
- **Checkpoint selection favours the baselines.** SalFoM's authors state early stopping on the target dataset's
  validation set, and TMFI-Net's training script keeps the best validation checkpoint. Their scores here are
  optimistic, so on this point the margins are conservative (§5.2, §5.8).
- **SalFoM's maps** come from a program that is not part of the thesis code, so their fidelity was not verified
  independently. That program repeats the first frame before the start of a video, whereas SalFoM's paper reverses the
  frames there, so the first fifteen maps of each video may differ from the authors' (§5.2). TMFI-Net's maps were
  checked against a published score.
- **TMFI-Net is the weaker baseline,** and it was added after the FROST results were known. SalFoM remains the harder
  test.

**Other limits.** CC decides, and the blur is tuned for CC. Overlap between V-JEPA 2's pre-training videos and DHF1K
cannot be ruled out (§5.8). The feature-prediction *objective* is not shown to be the cause: V-JEPA 2.1 also uses
it and scored lower.

**Demonstrated, suggested, claimed, unproven.**
- **Demonstrated.** On DHF1K validation, every ViT-g model and both ensembles beat both baselines at their best blur;
  every model beats TMFI-Net; the causal ensembles do so under the identical protocol.
- **Suggested.** That the advantage carries over to the official test set.
- **Claimed.** "The gain comes from the V-JEPA 2 encoder rather than from freezing as such" (one seed of UMT-L at 224²).
- **Unproven.** The test-set score; superiority over PredJSal or any other model; that freezing is better than
  adaptation in general.

---

## Part 2. RQ2: Does the predictor's error show where people look?

### 2.1 The question

> **RQ2.** Does the prediction error of the encoder's pretrained latent predictor ("predictive surprise") carry
> information about where people look, beyond that carried by simple appearance and motion cues? (§1.4)

**In plain words.** V-JEPA 2 comes with a predictor that guesses what a hidden part of a video looks like internally.
Where it guesses badly, something unexpected may be happening. Do people look at those places? And do the predictor's
errors tell us anything about gaze that simple cues (motion, unusual-looking regions, the centre of the screen) do not?

**The uncertainty it addresses.** The idea that the unexpected draws attention has strong support from models built on
hand-crafted features, notably the Bayesian surprise of Itti and Baldi (§1.2, §3.6). It had not been tested with the
learned predictor of a modern video model (§3.7). The original project was built on this hypothesis: the predictor's
error was meant to modulate the decoder, which gave the project its working name, SURGE (§4.4).

**Why it matters.**
- **If true,** prediction error would be a principled attention cue learned without any gaze data (§1.2).
- **If false,** understanding why clarifies what such predictors actually learn (§1.2).
- **For the thesis,** it decided the architecture: the first test determined whether the surprise
  branch would be built.

**What the thesis tries to find out.**
1. On their own, do the error maps point to fixations better than simple cues? (§5.5.1)
2. Combined with the simple cues, does the error add information, and in which direction? (§5.5.2)
3. Inside the model, can the decoder use the error? (§5.5.4)

**Assumptions behind the question.**
1. **The error stands for surprise.** The difference between predicted and actual representations (Eq. 4.8) is taken
   to be a reasonable measure of surprise. The thesis notes that it is a distance in feature space, not a change of
   belief as in Bayesian surprise (§5.8, construct validity).
2. **The released predictor behaves as it did in pre-training** when queried in these ways. This assumption needed two
   corrections, one for the mask token and one for the shape of the query (§2.2).
3. **These are the cues to beat.** Frame difference (motion), token atypicality (how unusual a region's features are)
   and the centre prior are the right simple cues.
4. **No training is needed.** Scoring the error maps zero-shot is a fair test of the cue itself.

**What would count as a convincing answer.**
- **For "yes".** The error maps beat the simple cues on their own, or they add information with a **positive** weight
  once the cues are controlled for. Either result should hold across readouts and frame rates.
- **For "no".** The failure should hold for different readouts (both forecasting and pre-training-like queries), for
  the correctly trained mask token, at more than one frame rate and after controlling for the centre bias. In addition,
  a decoder given the error should not benefit from it.

### 2.2 How the thesis approaches it (§4.5.1)

**The readout: "raw surprise".**
1. Take a 16-frame window. The first 8 frames are the context and the last 8 the target.
2. Encode the context on its own, so that no information leaks in from the target frames.
3. Let the predictor predict the target tokens from the context tokens.
4. Compare the predictions with the target tokens taken from an encoding of the whole window.

The raw surprise of a token is the mean absolute difference between the layer-normalised prediction and the actual
representation (Eq. 4.8).

**Contextual surprise.** The same error minus the error obtained when the context comes from another video. Only the
part of the error that depends on the true past remains.

**Reference cues.**
- **Token atypicality:** how far each target token lies from the average token of its frame, an "unusualness" measure.
- **Frame difference:** the absolute grey-level change between consecutive frames, a simple motion measure.
- **The empirical centre prior:** reported for scale.

**Scoring.** All maps were upsampled to 640×360, blurred with σ = 16 pixels and scored against the fixations of the 60
holdout videos, at about 4 frames per second (1,720 frames) and about 15 (7,904 frames). No training is involved.

**Two corrections made along the way.**
1. **The mask token.** The predictor marks each position it must predict with a learned mask token, Δ_y in Eq. 2.1.
   The released checkpoints store ten such tokens, but only the first was trained. The model-loading library reads the
   second by default, which is an untrained zero vector. The first run therefore used an untrained token. After this
   was found, every map was recomputed with the trained token and the same rule was applied again (§4.5.1).
2. **The shape of the query: the masked-tube error.** V-JEPA 2's pre-training masks spatial blocks across the whole clip
   in time. The predictor was therefore trained to fill in hidden regions, never to forecast the future. A second
   readout follows that geometry:
   - blocks of 4×4 tokens are hidden in all eight tubelets, a quarter of the tokens per pass;
   - four passes ensure that every token is predicted once.

   This readout matches pre-training in the *shape* of the mask but not in its *extent* (§4.5.1).

**Incremental information (Eqs. 4.9–4.11).** A map can be weak on its own and still add information to other cues, so
the thesis fits a **log-linear model** of where fixations fall (Eq. 4.9):
- The frame is divided into 45×80 cells. The probability that a fixation falls in a cell is proportional to
  exp(w₀·log(centre prior) + Σ wₖ·cueₖ).
- The model's quality is its information gain over the centre prior, in bits per fixation (Eq. 4.10).
- The **incremental information** U(e) of an error map is the gain with the error added to the cues {frame difference,
  token atypicality}, minus the gain without it (Eq. 4.11).
- The weights are fitted by maximum likelihood and **cross-fitted**: fitted on one half of the videos and scored on the
  other half, so the model cannot memorise the videos it is scored on.
- The **sign of the fitted weight** tells whether a higher error means more fixations or fewer.

### 2.3 The experiments

#### Experiment 2.1: The error maps as fixation cues (§5.5.1, Table 5.7)

- **Objective.** Decide whether to build the surprise branch.
- **Setup.** Zero-shot maps on the 60 holdout videos at about 4 and 15 frames per second: raw and contextual surprise,
  plus the masked-tube error (outside the rule), each with the trained and the untrained mask token.
- **Variables.** The type of map, the mask token and the frame rate. The measures are NSS, CC, and the information gain
  of an equal mixture of map and centre prior over the prior alone.
- **Rule (Table 4.1).** The branch is enabled only if a surprise map beats *both* token atypicality and frame difference
  on NSS, *and* has a positive information gain over the centre prior.
- **Results with the trained token.**
  - Raw surprise: NSS −0.665 [−0.763, −0.566] at 4 fps and −0.877 at 15 fps.
  - Contextual surprise: −0.239 and −0.660.
  - Masked-tube error: −0.958 and −0.942.
  - Reference maps: token atypicality +0.454 and +0.650; frame difference +0.810 and +0.803; centre prior +1.464 and
    +1.479.
- **Further results.** The information gain was negative for every map. Every paired difference between an error map
  and either simple cue lies below zero at both rates (Tables A.11–A.12). The untrained token gave the same picture, and
  correcting the token made the scores *more* negative.
- **Interpretation.** A negative NSS means that, on average, people looked at regions the predictor found *easier* than
  average to predict. The error maps are worse than the simple cues and point away from fixations.
- **What it means for RQ2.** The condition is not met with either token. The surprise branch was not built, and the model became
  FROST.

#### Experiment 2.2: Ruling out the "wrong query" explanation (§5.5.1, §5.5.3)

- **Objective.** Test whether the negative result arises because forecasting the second half of a clip is a task the
  predictor never saw.
- **Setup.** The masked-tube error, a pre-training-like query, against the forecasting error, both with the trained
  token.
- **Result.** The masked-tube error is the *most* negative map in the table, with NSS −0.958 at 4 fps.
- **What it means for RQ2.** The form of the query does not explain the sign, with the reservation that this readout
  hides less of the clip than pre-training did. With the mask-token correction, two explanations of the first negative
  result are set aside.

#### Experiment 2.3: Incremental information (§5.5.2, Table 5.8)

- **Objective.** A stand-alone score can be negative merely because a map is low at the centre of the frame, where
  fixations concentrate. Does the error still add information once the centre prior, motion and atypicality are in the
  model?
- **Setup.** The cross-fitted log-linear model (Eq. 4.9) on the 60 holdout videos, with intervals from a bootstrap over
  videos.
- **Rule (‡).** A map adds information if the 95 % interval of U lies above zero. The gain is negligible if the 90 %
  interval lies within ±0.01 bits. Otherwise the outcome is inconclusive. The primary comparisons, fixed in advance, are
  the raw surprise and the masked-tube error at about 4 fps with the trained token.
- **Results.**
  - Raw surprise: U = +0.0693 [+0.0346, +0.1065] bits per fixation, with fitted weights of −0.34 and −0.40 in the two
    halves.
  - Masked-tube error: U = +0.0619 [+0.0320, +0.0926], with weights −0.34 and −0.41.
  - For scale, the two simple cues together add +0.3300 bits over the centre prior. Removing frame difference costs
    0.1190 bits, and removing token atypicality costs 0.1845.
- **Interpretation.** The error does carry information beyond the simple cues, but with a negative sign. A cell whose
  error lies one standard deviation above its frame's mean receives 29 to 34 % *less* probability, other cues being
  equal. The amount is modest: about a fifth of what the two simple cues add. In the 2^IG reading of §0.4, that is
  about 5 % more probability on fixated cells, against about 26 % for the simple cues.
- **What it means for RQ2.** Taken literally, the question ("does it carry information beyond simple cues?") is
  answered **yes**. But the information is not the kind the surprise hypothesis predicts.

#### Experiment 2.4: A preliminary diagnostic (§5.5.3)

This diagnostic ran before the other tests, on eleven clips without gaze data and with the untrained token. Two findings:
- **The predictor uses the context.** Replacing a clip's past with another clip's past raised the mean error, from
  0.644 to 0.731.
- **The error reflects how unusual a region is, whatever the past.** The error map correlated at about 0.60 with token
  atypicality and at about 0.62 with the error computed from the *wrong* past. It correlated at about −0.11 with a
  central Gaussian, so it was lower at the centre.

This motivated the analysis of incremental information. That analysis shows the error is more than a stand-in for
atypicality or the centre bias, at least as Eq. 4.9 represents them.

#### Experiment 2.5: Can the decoder use the error? (§4.5.2, §5.5.4)

- **Objective.** The tests above compare the error with fixations directly. Neither shows whether a
  decoder, which already sees the encoder's features, can exploit it.
- **Setup.**
  - The masked-tube error (trained token), standardised within each tubelet, enters each pyramid level through a
    zero-initialised modulation (Eq. 4.12). The model therefore starts as FROST.
  - ViT-g, with a seed-0 screen.
  - As a control, the trained model is also scored with error maps rotated by 180°, which keep their statistics but no
    longer line up with the frame, and with zero maps.
- **Rule (Table 4.2).** Seeds 1 and 2 run only if seed 0 reaches a holdout CC of at least 0.5896. The modulation is adopted only if the three-seed rule finds an effect both over FROST and over the same model given the rotated maps.
- **Results.** The best epoch reached 0.5857, against 0.5866 for FROST (−0.0009), so the screen was not passed. With
  its own, rotated or zero error maps, the model scored 0.5857, 0.5856 and 0.5856.
- **Interpretation.** The decoder learned to ignore the error. Two readings remain (§5.5.4): the encoder's features may
  already contain that information, or three epochs on 540 videos may be too few for the modulation to learn to use
  it. The experiment does not distinguish between them.
- **What it means for RQ2.** Whatever the error adds to the simple cues, the trained decoder did not use it.

### 2.4 The reasoning chain

1. **Question.** RQ2, as quoted above.
2. **Hypothesis.** A high prediction error marks surprising events, and surprising events attract gaze (Bayesian
   surprise).
3. **Method.** Read out the error of the released predictor in two ways; compare it with simple cues on its own and in
   combination; give it to the decoder.
4. **Experiments.** The error maps with both tokens, the masked-tube readout, the analysis of incremental information, and
   the predictability-modulated decoder.
5. **Results.** The error maps are anti-correlated with fixations and worse than simple cues. They add a little
   information, but with a negative weight. The decoder ignores them.
6. **Interpretation.** The error carries information, but observers look *less* often where it is high.
7. **Answer.** Yes, the error carries information beyond simple cues, but not in the way the surprise hypothesis
   predicts. For this predictor and these readouts, the error does not behave as a signal that attracts gaze (§6.1).

### 2.5 The results in plain language

- **People's eyes avoid the hot spots of the predictor's "surprise heatmap".**
- **The thesis checked three alternative explanations.** The result is not a software bug (the mask token), not a
  mismatched query (forecasting instead of filling in), and not the centre bias in disguise.
- **The heatmap helps a little, in reverse.** Once motion and "unusualness" are known, it still improves the prediction
  of where people look, by indicating where they will *not* look.
- **A trained model given the heatmap simply ignored it.**

> *Hypothetical example.* A person walks past a hedge. The predictor may find the hedge's fine leaves hard to predict
> (a high error) and the person's face easy (a low error). People look at the face, so the error map is "hot" where
> nobody looks and anti-correlates with gaze. This illustrates *one possible* mechanism; the thesis does not test it.
> In its words, "What the error measures that draws gaze away was not established" (§5.5.3). Its future work proposes
> measuring texture, motion and object boundaries in high-error regions (§6.3).

### 2.6 Critical examination

**Does the evidence answer the question?** For this predictor and these readouts, yes, and robustly. Two mask tokens,
two readouts, two frame rates, stand-alone and combined analyses, and a test inside the decoder all agree in sign.

**Strengths of the design.**
- The rule was written in advance and, after the mask-token error, applied again unchanged.
- Cross-fitting stops the log-linear weights from fitting the very videos they are scored on.
- The rotated-map control of the modulated decoder separates use of the error's content from use of its
  statistics.

**Limits and alternative explanations.**
- **The construct.** The error is a distance between representations, not a change of belief; Itti and Baldi's
  Bayesian surprise is a different quantity (§5.8). The thesis therefore states that the result does not refute
  surprise-based accounts of attention (§6.1).
- **The predictor.** It was trained to fill in hidden regions, not to forecast. A predictor trained to forecast might
  behave differently (§5.5.3); this was not tested.
- **The readout's extent.** The masked-tube readout hides a quarter of the tokens per pass, less than pre-training
  did.
- **The data.** The holdout has only 60 videos, and the secondary comparisons received no correction for multiplicity,
  as §5.5.2 states.
- **The model's form.** The centre bias and the cues enter the log-linear model in a particular parametric form, so
  "beyond simple cues" holds *as Eq. 4.9 represents them*. Interactions and non-linear effects are not modelled.
- **The decoder test.** It used one seed and cannot tell redundancy apart from too little training.
- **The mechanism.** What the error measures is not established.

**Demonstrated, suggested, claimed, unproven.**
- **Demonstrated.** The error maps of the released V-JEPA 2 predictor are anti-correlated with fixations and worse
  than frame difference and token atypicality, with both tokens and at both frame rates. Combined with the centre prior
  and the simple cues, the raw and masked-tube errors add information with a negative weight (primary comparisons,
  ‡ rule).
- **Suggested.** The decoder cannot use the error (one seed; screen only).
- **Claimed.** "It does not behave as a surprise signal that attracts gaze". This is supported for this predictor and
  these readouts, and the thesis itself limits the claim to them.
- **Unproven.** Why the error repels gaze, and whether other measures of surprise (forecasting predictors, changes of
  belief) would attract it.

---

## Part 3. RQ3: What does it cost, and can the cost be cut further?

### 3.1 The question

> **RQ3.** How much computation does the approach need per output frame compared with the re-scored models, and can
> that cost be reduced further without a loss of accuracy? (§1.4)

**In plain words.** A very large frozen encoder sounds expensive. But one pass produces maps for sixteen frames. How
does the bill per frame compare with SalFoM's and TMFI-Net's? And can it be halved again for free?

**Its origin.** The question goes back to the proposal, which estimated the cost per output frame in advance and
expected FROST to be about ten times cheaper than a sliding window of the kind SalFoM uses (§5.7, "Relation to the
original proposal").

### 3.2 How the thesis measures cost (§4.8.3)

- **Operations.** FLOPs on one clip, divided by the output frames the pass serves: 16 offline, 1 causal, 32 for the
  two halvings. A multiply–add counts as two operations, and attention products are included. For SalFoM, the encoder
  alone is counted; for TMFI-Net, the whole model.
- **Time.** 50 timed passes after 10 warm-up passes on one RTX A5000, bfloat16, batches of 1 and 8, median. Decoding,
  resizing and blur are excluded for all models.
- **Criterion (‡, and § for TMFI-Net).** The claim of an efficiency advantage is withdrawn if the baseline needs less
  than **twice** the time per output frame of offline FROST ViT-g, at either batch size.

### 3.3 The experiments

#### Experiment 3.1: Operations per output frame (§5.6.1, Table 5.9)

| Model | TFLOPs per output frame | Relative to offline ViT-g |
|---|---|---|
| SalFoM (encoder only) | 2.87 | about 9× |
| TMFI-Net | 0.715 | 2.2× |
| FROST ViT-g, offline / causal | 0.328 / 5.26 | 1× / 16× |
| FROST ViT-L, offline / causal | 0.114 / 1.82 | about 0.35× / 5.5× |

SalFoM needs about 25 times, and TMFI-Net 6.3 times, the operations of offline ViT-L.

#### Experiment 3.2: Measured time (§5.6.1, Table 5.10)

- **SalFoM:** 22 to 26 times the time of offline ViT-g and 41 to 64 times that of offline ViT-L, in three runs at both
  batch sizes. In the later session with TMFI-Net it was 23 and 27 times ViT-g.
- **TMFI-Net:** 9.0 times (batch 1) and 11.2 times (batch 8) the time of offline ViT-g; 18 and 27 times that of ViT-L.
- **The criterion of 2× is met against both baselines.**
- **Why time ratios exceed operation ratios.** They also reflect implementations: SalFoM forms its attention matrix
  explicitly, FROST uses a fused kernel. The share was not measured.

#### Experiment 3.3: The cost of causal prediction (§5.6.1)

A causal model needs one pass per output frame, so the sixteen-fold saving is gone.

| Single causal model | Against SalFoM: operations / time | Against TMFI-Net: operations / time |
|---|---|---|
| ViT-L | about two thirds / 0.25–0.39× | 2.5× / 0.58× at batch 8; at batch 1, 0.88× but **not established** |
| ViT-g | about 1.8× / 0.61–0.73× | 7.3× / 1.78× (batch 1) and 1.43× (batch 8) |

- **The batch-1 caveat.** Causal ViT-L's times varied widely (inter-quartile range 77.8–118.4 ms, against 92.3 ms for
  TMFI-Net). Do not claim that it is faster at batch 1.
- **Ensembles** need three times as much again. The causal ViT-L ensemble, the one that beats SalFoM, needs about 1.9
  times SalFoM's encoder computation and 0.75 to 1.17 times its time.
- These causal comparisons are descriptive; the criterion concerned the offline model.

#### Experiment 3.4: Cost against PredJSal, derived (§5.6.2, Table 5.11)

PredJSal uses the same ViT-g encoder on the same 16 × 256² clip, but fine-tunes it and runs it once per output frame.
It was not run here: its encoder's operations come from FROST's count, its other figures from its paper.

| | FROST ViT-g | PredJSal | Source of the PredJSal value |
|---|---|---|---|
| TFLOPs per output frame | 0.328 offline, 5.26 causal | at least 5.09 (encoder only) | derived |
| Time per output frame, batch 8 | 7.6 ms (RTX A5000) | about 91 ms, i.e. 11 fps (A100) | reported |
| Trained parameters | 7.39 M | about 1 B | reported |
| Training, 3 epochs on DHF1K | about 31 min, 10 GB of 24 GB | about 6 h, on a 64 GB A100 | estimated from 2.9 it/s |
| Size of a trained model | 29.6 MB + the unchanged encoder | 4,229 MB | reported |
| DHF1K validation CC | 0.600 single, 0.603 ensemble | 0.610 (other code) | reported |

- **15.5× is a lower bound.** PredJSal's temporal attention and its decoder (512 × 512 maps) are not counted.
- **Times are not compared.** Different GPUs, and the paper does not describe its timing.
- **Causally, there is no saving.** Causal FROST needs 5.26 TFLOPs for the whole model, about PredJSal's encoder alone.
- **The two kinds of saving separate here.** Inference is cheaper because one pass serves sixteen frames. Training is
  cheaper because the encoder is frozen (no gradients through it, 0.7 % of the parameters trained) and because an
  epoch of FROST draws 4,320 clips against PredJSal's 21,351.
- This comparison was not among the criteria fixed in advance.

#### Experiment 3.5: Two ways to halve the offline cost (§5.6.3, §5.6.4; Tables 5.12 and 5.13, Fig. 5.5)

| Change | Encoder | TFLOPs per frame | ΔCC [95 %] | 90 % interval | Outcome |
|---|---|---|---|---|---|
| Temporal stride 4 | ViT-L | 0.114 → 0.057 | +0.0029 [−0.0009, +0.0068] | [−0.0003, +0.0062] | inconclusive |
| Decoder state across windows | ViT-g | 0.328 → 0.164 | +0.0044 [−0.0009, +0.0098] | [+0.0001, +0.0089] | inconclusive |

- **Stride 4** reads every fourth frame, so a window spans twice as long. It was higher in all three seeds.
- **Decoder state.** Windows do not overlap, and a buffer carries each temporal convolution's memory from one window to
  the next. Against the standard decoder *of the same runs* it was an effect: +0.0051 [+0.0022, +0.0083]. The primary
  comparison, with separately trained models, was inconclusive, so the state was **not adopted**.
- **Read outside the rules,** both 90 % intervals exclude a loss as large as 0.003: neither change is *measurably* less
  accurate. No rule tested for non-inferiority.
- **The combination** (a quarter of the cost) was not tested.

### 3.4 The answer (§6.1)

Offline, FROST ViT-g needs about a ninth of SalFoM's encoder computation and less than a twentieth of its time, and
less than half of TMFI-Net's operations and a ninth to an eleventh of its time. Against PredJSal, which uses the same
encoder, a derived count gives at most a fifteenth of its operations per output frame, and FROST trains 0.7 % of the
parameters in about half an hour. The saving in inference is lost in causal use.
Halving the offline cost again without a loss of accuracy is suggested, not established.

> *Hypothetical example.* A bus that carries sixteen passengers may burn more fuel than a car and still use less per
> passenger. FROST is the bus. Causal prediction makes the bus carry one passenger per trip.

### 3.5 Critical examination

- **Accuracy and cost belong together.** The cheap offline figures are for *single* models. A three-seed ensemble as
  implemented costs three times as much. Do not quote the ensemble's accuracy with a single model's cost.
- **Two baselines only.** Lighter models that were not measured, such as ViNet-S, may be cheaper (§5.7).
- **One graphics card,** and implementations differ.
- **Where the saving comes from.** In inference, from sixteen frames per pass, not from freezing. In training, freezing
  does save: 0.7 % of the parameters are trained, within 10 GB (§5.6.2).
- **Demonstrated.** The offline advantage in operations and time over both baselines; its loss in causal use.
- **Derived, not measured.** The advantage of at least 15× over PredJSal; its times, memory and training figures are
  its authors'.
- **Suggested.** That either halving costs no accuracy.
- **Unproven.** Combining the halvings; efficient causal prediction; PredJSal's cost measured on the same GPU.

---

## Part 4. How the three questions fit together

The general objective (§1.5.1) is to design, implement and rigorously evaluate a video saliency model built on a frozen
self-supervised encoder, and to test whether the encoder's own prediction error is a useful cue for attention. RQ1 and
RQ3 serve the first half (accuracy and price); RQ2 serves the second.

```
Evaluator check (5.2) ...... underlies every "same evaluator" claim
Encoder choice (5.3) -----+
                          +--> FROST --> RQ1: accuracy against SalFoM and TMFI-Net (5.4)
Surprise test (5.5.1) ----+       |
  (surprise not included)         +------> RQ3: cost against the same two models (5.6)
        |
        +--> RQ2: incremental information, and the error as a decoder input (5.5.2 to 5.5.4)
```

| Experiment | Serves | How |
|---|---|---|
| Causal control (§5.4.2) | RQ1, RQ3 | Makes the protocol identical; shows what it costs |
| Re-scoring and timing TMFI-Net | RQ1, RQ3 | A second baseline for accuracy and for cost |
| Error maps (§5.5.1) | RQ2 | Also decided that the model has no surprise branch |
| Cost against PredJSal (§5.6.2) | RQ3 | Same encoder: separates the saving of sixteen frames per pass (inference) from that of freezing (training) |
| Decoder state (§5.6.4) | RQ3 | Accuracy at half the cost |

### What remains open

| RQ | Answered | Still open |
|---|---|---|
| RQ1 | Yes on DHF1K validation against both baselines (ViT-g; at ViT-L, only the ensemble against SalFoM) | The official test set; PredJSal and other models; full fine-tuning |
| RQ2 | The sign and size of the information, for one predictor | What the error measures; other measures of surprise |
| RQ3 | The offline cost against both baselines; no saving in causal use; against PredJSal, derived | Halving without a loss; combining the halvings; PredJSal's cost measured on the same GPU |

### One-line answers for a defence

| RQ | Answer | Strongest evidence | Main caveat |
|---|---|---|---|
| 1 | With ViT-g, yes, against both re-scored models | Causal ViT-g ensemble: +0.029 [+0.019, +0.040] over SalFoM and +0.052 [+0.038, +0.066] over TMFI-Net, at their best blur (Table 5.6) | Validation set; PredJSal reports higher scores and could not be re-scored |
| 2 | The error carries information, but people look *away* from high error | U = +0.069 bits with weights −0.34 and −0.40 (Table 5.8); NSS −0.665 (Table 5.7) | One predictor; a feature-space error is not a change of belief |
| 3 | Offline, about a ninth of SalFoM's and under half of TMFI-Net's operations, and by a derived count at most a fifteenth of PredJSal's; causally, no saving | 22–26× SalFoM's and 9–11× TMFI-Net's time against a criterion of 2× (§5.6.1) | The two halvings were inconclusive; single models, one card; PredJSal not run |

---

## Part 5. Check your understanding

Try to answer each question before reading the answer.

1. **Each baseline's best blur was chosen on the test set. Why does that make the comparison stronger?** It gives the
   baseline an advantage it could not have in practice, so an advantage that survives it is conservative.
2. **Why add TMFI-Net, and why does SalFoM remain the harder test?** So that the claim does not rest on one model.
   SalFoM scores higher (0.5741 against 0.5516 at their best blur), and single ViT-L models do not reliably beat it.
3. **You knew your own results before adding TMFI-Net. Is that a problem?** It is disclosed (§5.8, §B.2). The rules
   were written before any TMFI-Net map, count or time existed, and they reuse the SalFoM rules.
4. **Is FROST state of the art?** Not shown. PredJSal reports 0.610 on validation with other code and could not be
   re-scored.
5. **What does the causal control remove, and what does it leave unequal?** It removes access to later frames. It leaves
   the encoder, input resolution and training unequal.
6. **Why does the frozen UMT-L result matter?** It shows that freezing an encoder and adding this decoder does not by
   itself beat SalFoM.
7. **Why is a negative NSS of the error maps not enough for RQ2?** A map can score negatively just because it is low at
   the centre. The incremental analysis controls for the centre and the simple cues, and the weight is still negative.
8. **What would RQ2's results have looked like if the surprise hypothesis were true?** A positive NSS above the simple
   cues, a positive weight, and a decoder that scores worse with rotated error maps.
9. **What is the difference between "inconclusive" and "equivalent"?** Equivalent means that any difference larger than
   the margin is ruled out. Inconclusive means the data cannot decide, as for the stride of four and the decoder state.
10. **Where does the efficiency come from, and why does it vanish in causal use?** From sixteen output frames per pass.
    A causal model needs one pass per output frame.
11. **Is causal ViT-L faster than TMFI-Net?** At batch 8, yes (0.58×). At batch 1 a difference is not established. It
    needs 2.5 times the operations.
12. **Did you write all your rules before seeing any result?** Before the runs they govern, yes. Not before every other
    result: the rules marked †, ‡ and § were written after the main results were known (Table 4.1).
13. **Is FROST cheaper than PredJSal?** Offline, yes, by a derived count: PredJSal's encoder alone needs at least 15
    times FROST's operations per output frame, and FROST trains 0.7 % of the parameters in about half an hour.
    Causally, the operations are about the same. Nothing was measured side by side, and PredJSal reports higher
    accuracy.
