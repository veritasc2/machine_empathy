# Ilumina

**See the emotions a piece of media is engineered to provoke — in the brain, before you feel them.**

Ilumina runs video, audio, text, or images through Meta's [TRIBE v2](https://github.com/facebookresearch/tribev2) brain encoding model to predict the fMRI response a human would have to the stimulus, then asks a sharper question:

> *Is this content statistically engineered to trigger fear, anger, disgust, sadness, or pity?*

It maps predicted cortical activity onto emotion-relevant brain regions (Destrieux atlas), scores each emotion, and tests significance against a baseline distribution of neutral stimuli. The output isn't a vibe — it's a p-value.

---

## Why this exists

Modern media — ads, news segments, political clips, recommendation-feed bait — is increasingly optimized to manipulate emotion. We don't have good tools to *measure* that manipulation on a single piece of content without putting humans in scanners.

TRIBE v2 changes that: it's a pretrained multimodal model (LLaMA 3.2 + V-JEPA2 + Wav2Vec-BERT) that predicts ~20k cortical vertices of fMRI activity from any naturalistic stimulus. Ilumina turns that capability into a usable detector.

- 🎯 **One command, one verdict** per emotion: score, z-stat, p-value, significant yes/no.
- 🧠 **Neuroscience-grounded**, not sentiment-classifier guesswork — uses real emotion-region mappings (amygdala, insula, ACC, vmPFC, etc.).
- 🎞️ **Multimodal in, structured out**: video / audio / text / image → JSON report + optional brain plots.
- 🧪 **Statistical, not impressionistic**: every score is tested against a baseline of neutral stimuli (z-score or permutation).

---

## Quickstart

```bash
# 1. Environment (Conda + Python 3.11)
conda env create -f environment.yml
conda activate ilumina

# 2. Install
pip install -e .

# 3. Analyze something
ilumina analyze path/to/clip.mp4 --emotions anger,fear,sadness --visualize -o report.json
```

You'll need a HuggingFace token with access to `meta-llama/Llama-3.2` (TRIBE v2's text backbone).

### Example output

```
Stimulus: political_ad.mp4   (video, 32.0s)

Emotion     Score    z      p        Significant
─────────────────────────────────────────────────
anger       0.81    3.42   0.0006   ✓
fear        0.62    2.11   0.0174   ✓
disgust     0.44    1.18   0.119
sadness     0.39    0.92   0.179
pity        0.21   -0.34   0.633
```

---

## How it works

```
 stimulus ──► TRIBE v2 ──► cortical predictions (T × ~20k vertices)
                              │
                              ▼
                    Destrieux atlas ROI extraction
                              │
                              ▼
                  emotion → region weighted scoring
                              │
                              ▼
              z-test / permutation vs. neutral baselines
                              │
                              ▼
                       JSON report + plots
```

Emotion → region mappings live in [`ilumina/emotions/definitions.py`](ilumina/emotions/definitions.py) and are fully configurable — add your own emotion or remap regions without touching the pipeline.

Build your own baseline distribution from a corpus of neutral clips:

```bash
python -m scripts.build_baselines --stimuli-dir path/to/neutral/clips --output baselines/
```

---

## Commands

| Command | What it does |
|---|---|
| `ilumina analyze <file>` | Run the full pipeline on a stimulus |
| `ilumina emotions` | List supported emotions and their brain-region mappings |

Key flags: `--emotions`, `--method zscore|permutation`, `--baseline-dir`, `--visualize`, `--device cuda|mps|cpu`, `--cache-dir`.

---

## Use cases

- **Media literacy** — quantify which emotions a clip is engineered to provoke.
- **Ad / political-content auditing** — measure manipulation independently of self-report.
- **Content moderation research** — flag affectively engineered material at scale.
- **Neuroscience tooling** — a clean wrapper around TRIBE v2 with ROI extraction built in.

Ilumina is a research tool. It tells you what brain response a stimulus is *predicted* to elicit — not what any individual viewer will actually feel.

---

## About / Status

I did cognitive social science research at Johns Hopkins, and Ilumina is my attempt to push some of that thinking into a tool people can actually run. It's early but working — pipeline, CLI, atlas mapping, emotion scoring, and statistical testing are in place; baselines and visualization are still evolving.

There are already people building genuinely amazing products in this space — neuroscience-informed media analysis, affective computing, and brain-aligned content tooling are quietly having a moment. If you're one of them, **please fork this and build on top of it.** I'd rather see Ilumina turn into ten better things than sit pristine on my GitHub.

Issues, PRs, and emotion-mapping critiques from neuroscience folks are very welcome. And if this is the kind of thing you'd want to exist — **star the repo**, it genuinely helps.

---

## Credits

Built on [TRIBE v2](https://github.com/facebookresearch/tribev2) (Meta AI), the Destrieux cortical atlas, and [nilearn](https://nilearn.github.io/). MIT licensed.
