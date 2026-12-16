# Multi-Label Hate Speech & Abusive Language Detection for Indonesian Twitter

> **Content warning:** this project works with real hateful and abusive tweets. The examples in the notebook contain offensive language.

A deep-learning NLP system that reads an Indonesian tweet and tells a content moderator, in one pass:

1. **Is it hate speech?** And separately, **is it abusive** (crude or offensive language)?
2. If it is hate speech: **who is targeted** (one individual or a group), **what it is about** (religion, race, physical traits, gender, or other), and **how severe** it is (weak, moderate, strong).

The goal is to help trust & safety teams **sort their review queue by urgency**, so that a strong incitement against a religious group is reviewed before a mild insult aimed at one person.

*Course project for CDS4121 Natural Language Processing (Calvin Institute of Technology), by Chrisustomus Boimau and Reuben Zachary Susanto.*

---

## Table of Contents

- [Why this problem matters](#why-this-problem-matters)
- [What the system outputs](#what-the-system-outputs)
- [Results at a glance](#results-at-a-glance)
- [How it works (plain-language overview)](#how-it-works-plain-language-overview)
- [The three models](#the-three-models)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Running the notebook](#running-the-notebook)
- [Files the notebook produces](#files-the-notebook-produces)
- [How to read the metrics](#how-to-read-the-metrics)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Team](#team)
- [Acknowledgements and references](#acknowledgements-and-references)

---

## Why this problem matters

Moderators on Indonesian Twitter/X receive far more problematic tweets than they can review one by one. Most existing tools give a **yes/no answer** ("is this hateful?"). That answer does not say **how urgently** a tweet needs attention.

Simple keyword filters also fail, because hatefulness and crude words are not the same thing:

| Tweet (from the dataset) | Contains swear words? | Labelled as |
| --- | --- | --- |
| *"Cina perusak bangsa!! Usir !! Stuju??"* | No | **Hate speech, strong** |
| *"Edan emang goollnya fabiano!!"* ("That goal was insane!") | Yes | Abusive, but praise, **not** hate speech |

In the dataset, **2,251 hate-speech tweets contain no abusive words at all**, and 1,742 abusive tweets are not hateful. A model has to understand meaning, not just spot bad words.

## What the system outputs

For every tweet, the model returns **12 yes/no labels**, organised as a hierarchy:

    Tweet
    ├── HS (hate speech)?            ── yes/no
    ├── Abusive?                     ── yes/no   (independent of HS)
    └── only if HS = yes:
        ├── Target    → exactly one of:  Individual | Group
        ├── Category  → one or more of:  Religion | Race | Physical | Gender | Other
        └── Level     → exactly one of:  Weak | Moderate | Strong

The dataset follows a fixed rule: an attack on an **individual** is either *Weak* or *Strong*, and an attack on a **group** is either *Moderate* or *Strong*. The proposed model is built so that its predictions **always respect these rules**.

## Results at a glance

All numbers are the mean ± standard deviation over **4 training runs with different random seeds** (50, 54, 59, 65), measured on a held-out **test set of 1,294 tweets** that was never used for training or model selection. Bold marks the best value in each column.

| Model | Macro-F1 (main metric) | Micro-F1 | Target F1 | Category F1 | Severity F1 | Impossible label combinations |
| --- | --- | --- | --- | --- | --- | --- |
| BiLSTM + attention (classic baseline) | 0.620 ± 0.016 | 0.732 | 0.668 | 0.490 | 0.661 | 6.0% of tweets |
| IndoBERT, flat classifier (modern baseline) | 0.708 ± 0.015 | **0.790** | **0.736** | 0.610 | **0.734** | 4.0% of tweets |
| **Proposed hierarchical IndoBERT** | **0.732 ± 0.012** | 0.786 | 0.724 | **0.682** | 0.723 | **0%** |

**What this means in plain terms**

- **Pre-trained language models make the biggest difference.** The two IndoBERT models beat the BiLSTM trained from scratch by about 9 to 11 points of macro-F1.
- **The proposed design adds a further +2.4 points of macro-F1**, and almost all of it comes from the rare hate categories: physical (+17.4 points), gender (+15.6) and religion (+2.9). Category F1 rises from 0.610 to 0.682.
- **It is not better everywhere.** The flat IndoBERT is slightly better at detecting HS/Abusive (0.886 vs 0.879), at choosing the target (0.736 vs 0.724), and at choosing the severity (0.734 vs 0.723). Severity F1 is about the same for strong attacks (0.811 vs 0.809).
- **Its outputs are always well-formed.** A moderator never sees "hate speech, but no target" or "individual attack with moderate severity". The flat IndoBERT produces such contradictions in about 1 of every 25 tweets, and the BiLSTM in about 1 of every 17.
- **Being honest about the margin:** the proposed model beats the flat IndoBERT in all 4 seeds, on both validation (+2.2 points) and test (+2.4 points). A paired t-test over the seeds gives p ≈ 0.02 on validation and p ≈ 0.06 on test. With only 4 runs, and with the flat baseline possibly under-trained (see [Limitations](#limitations-and-responsible-use)), this is moderate evidence, not proof.

**Per-label quality of the best checkpoint (proposed model, seed 50, test set)**

| Works well | Usable with care | Weak spots |
| --- | --- | --- |
| Abusive (F1 0.92), HS (0.85), HS_Strong (0.80), Other (0.79) | Race, Individual, Weak, Group, Religion, Moderate (0.65–0.77) | **HS_Gender** (0.56, misses half), **HS_Physical** (0.72 on this run, but 0.63 averaged over seeds: unstable) |

## How it works (plain-language overview)

    flowchart (render as Mermaid on GitHub):
    Raw tweets (13,169) → Clean text → Remove duplicates & contradictory labels (12,940)
    → Split 80/10/10 keeping rare labels balanced → Train 3 models (40-trial random search each)
    → Retrain best settings × 4 seeds → Test once on held-out tweets → Compare + error analysis

1. **Cleaning.** Tweets are full of noise: leftover byte codes (`\xf0\x9f...`), `RT` prefixes, chains of `USER USER USER`, repeated letters (`bangsaaaat`). These are normalised so the model sees the words, not the artefacts. For the BiLSTM only, Indonesian slang (*gw → saya, yg → yang*) is mapped to formal words with a dictionary, because that model knows only words seen in training. IndoBERT already understands informal Indonesian.
2. **De-duplication.** The same tweet sometimes appears twice, occasionally with *different* labels. Duplicates are removed so a tweet cannot appear in both training and test data (that would inflate scores), and contradictory ones are dropped.
3. **Fair splitting.** The data is split 80% train / 10% validation / 10% test. Some labels are rare (only about 2.3% of tweets are gender-based hate), so a random split could leave too few of them in the test set. *Iterative stratification* keeps every label's share within 0.16 percentage points of the full dataset in every split. A random split can be off by up to 2.8 points.
4. **Training and tuning.** Each model is tried with 40 random combinations of settings (learning rate, layer sizes, dropout, ...). Each combination trains on half the training data and is scored on the validation set. The best combination is then retrained on the full training set with 4 different random seeds, to check that the result is stable.
5. **Testing.** Each final model is evaluated **once** on the test set. The overall winner is chosen by **validation** score, never by test score, so the test number stays an unbiased estimate.

## The three models

| | Model 1: BiLSTM + Attention | Model 2: IndoBERT (flat) | Model 3: Proposed (hierarchical IndoBERT) |
| --- | --- | --- | --- |
| **Idea** | Reads the tweet word by word, forwards and backwards, and learns which words matter most | Uses a large model pre-trained on Indonesian text, plus a small classifier | Same pre-trained model, but the classifier mirrors the label hierarchy |
| **Text input** | Cleaned + slang-normalised words | Cleaned text, IndoBERT sub-word tokens | Cleaned text, IndoBERT sub-word tokens |
| **How labels are predicted** | 12 independent yes/no outputs | 12 independent yes/no outputs | HS & Abusive: yes/no. Target × Severity: one 4-way choice. Category: yes/no each. All sub-labels switched off when HS = no |
| **Parameters** | 10.1 M | 126.7 M | 142.3 M |
| **Pre-trained?** | No (learned from scratch) | Yes (`indobenchmark/indobert-base-p1`) | Yes (same) |

**What makes Model 3 different (technical summary)**

- **Group attention pooling:** three learned "queries" (one each for HS/Abusive, target-severity, and category) each pick out the words most relevant to their own question, instead of sharing a single sentence summary.
- **HS feature gate:** a learned sigmoid gate, computed from the HS/Abusive features, scales the target-severity and category features. The search selected it for the final model (`use_hs_gate = True`).
- **Joint target × severity head:** the four legal combinations (Individual-Weak, Individual-Strong, Group-Moderate, Group-Strong) are predicted with a single softmax, so illegal pairs cannot occur.
- **Asymmetric Loss (ASL)** for the rare categories, which down-weights the many easy "no" examples.
- **Marginal consistency loss** (weight 0.10 in the final model) and **uncertainty weighting** to balance the sub-tasks automatically.
- **Hierarchical decoding:** if HS = no, every sub-label is set to no. If HS = yes, at least one category is always chosen.

## Repository structure

    .
    ├── main.ipynb                          # the full pipeline (EDA → preprocessing → models → evaluation)
    ├── README.md
    ├── data/
    │   ├── raw/
    │   │   ├── main.csv                    # = re_dataset.csv from the original dataset repo
    │   │   └── indonesia_formalization_data.csv   # = new_kamusalay.csv (slang → formal dictionary)
    │   └── processed/
    │       └── data_split.json             # created by the notebook (train/val/test/hp_train indices)
    ├── models/                             # created: one checkpoint per model × seed
    └── results/                            # created: search logs, training histories, test reports

## Getting started

### Requirements

- **Python** 3.10 or newer (the code uses `X | None` type hints).
- **Hardware:** an NVIDIA GPU is strongly recommended. The recorded run used batch size 32, with bfloat16 mixed precision when the GPU supports it. If you run out of GPU memory, lower `CONFIG['BATCH_SIZE']`. The notebook also runs on Apple Silicon (`mps`) or CPU, but much more slowly.
- **Internet access** on the first run, to download `indobenchmark/indobert-base-p1` from Hugging Face.

### Installation

    python -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate

    pip install torch                    # pick the CUDA build for your GPU from pytorch.org
    pip install transformers scikit-learn scipy pandas numpy matplotlib seaborn tqdm \
                iterative-stratification jupyter

### Get the data

1. Download `re_dataset.csv` and `new_kamusalay.csv` from the original dataset repository:
   <https://github.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection>
2. Rename and place them as:
   - `data/raw/main.csv` ← `re_dataset.csv`
   - `data/raw/indonesia_formalization_data.csv` ← `new_kamusalay.csv`

All paths and global settings live in the `CONFIG` dictionary in the third cell of the notebook.

## Running the notebook

Run the cells **top to bottom**: later sections depend on objects created earlier. The notebook is organised as follows.

| Section | What happens | Typical time* |
| --- | --- | --- |
| 1–2. Background & research questions | Problem statement | – |
| 3. EDA | Label counts, imbalance, label correlations, tweet length, noise patterns | < 1 min |
| 4. Decision log | Table of every design decision, the alternative, and the evidence | – |
| 5. Preprocessing | `TweetCleaner`, de-duplication (13,169 → 12,940 tweets) | < 1 min |
| 6–7. Dataset & splitting | Vocabulary, iterative stratification, DataLoaders | < 1 min |
| 8. Models | Loss functions and the three model classes | – |
| 9. Train / eval / test functions | Training loop with early stopping, metrics, checkpointing | – |
| 10. Hyperparameter search | 40 random trials per model on `hp_train` | BiLSTM ≈ 15 min, IndoBERT flat ≈ 36 min, Proposed ≈ 35 min |
| 11. Final training | Best settings × 4 seeds, full training set (12 runs) | not timed in the notebook |
| 12. Testing | Every checkpoint is evaluated once on the test set | minutes |
| 13. Evaluation | Mean ± std per model, per-label F1, overfitting check, confusion matrices | < 1 min |
| 14. Error analysis | Which tweets fail and why | < 1 min |
| 15. Conclusions | Answers to the research questions, limitations, usage notes | – |

\*Search times are the summed trial times from the recorded run on a single CUDA GPU. Your times will vary.

**Resuming after a restart.** Search results are written to `results/hyperparameter_search_<model>.csv` after every trial, and section 11 reloads them with `load_search_results()` if `hp_results` is empty. Final checkpoints are saved with fixed seeds (`FINAL_SEEDS`), so sections 12–14 can be re-run without retraining as long as `models/` is intact.

**Quick configuration changes**

| Want to... | Change |
| --- | --- |
| Make the search faster | `CONFIG['N_ITER_HYPERPARAMETER']` (default 40) or `HP_TRAIN_FRACTION` (default 0.5) |
| Use fewer or more seeds in final training | `CONFIG['STABILITY_SEED_CHECK']` (default 4) |
| Fit a smaller GPU | `CONFIG['BATCH_SIZE']` (default 32) |

### Trying the best model on a new tweet

After running the notebook through section 13, `best_model` is in memory:

    text = cleaner_bert("contoh tweet yang ingin diperiksa")
    enc = tokenizer([text], truncation=True, max_length=128, return_tensors="pt").to(CONFIG['DEVICE'])

    best_model.eval()
    with torch.no_grad():
        logits = best_model(input_ids=enc["input_ids"], attn_mask=enc["attention_mask"]).float().cpu()

    labels = decode_predictions(best_model, logits)[0]          # 12 values of 0/1
    probs = best_model.predict_probability(logits)[0].numpy()   # 12 probabilities
    print({name: (int(l), round(float(p), 3)) for name, l, p in zip(CONFIG['LABELS'], labels, probs)})

## Files the notebook produces

| File | Contents |
| --- | --- |
| `data/processed/data_split.json` | Row indices of train / val / test / hp_train, for exact reproducibility |
| `results/hyperparameter_search_<model>.csv` | Every search trial: settings, best epoch, validation scores, minutes |
| `results/history_<model>_seed<seed>.csv` | Per-epoch train loss, val loss, val macro/micro-F1, learning rate |
| `results/final_train_<model>.csv` | Validation scores of each final run |
| `models/<model>_seed<seed>.pt` | Best-epoch weights + settings + validation metrics |
| `results/test_report_<model>_seed<seed>.csv` | Precision / recall / F1 per label on the test set |
| `results/test_all_runs.csv`, `results/final_summary.csv` | All test runs, and mean ± std per model |

## How to read the metrics

| Metric | Plain-language meaning | Why we use it |
| --- | --- | --- |
| **Precision** | Of the tweets the model flagged, how many were truly that label? | Low precision means moderators waste time on false alarms |
| **Recall** | Of the tweets that truly had the label, how many did the model catch? | Low recall means harmful tweets slip through |
| **F1** | The balance (harmonic mean) of precision and recall | One number per label |
| **Macro-F1** *(main metric)* | Average F1 over the 12 labels, each label counted equally | Rare labels such as *Gender* count as much as common ones |
| **Micro-F1** | F1 over all label decisions pooled together | Dominated by frequent labels |
| **Hamming loss** | Share of the 12 × N yes/no decisions that are wrong | Lower is better |
| **Accuracy (exact match)** | Share of tweets where **all 12** labels are right | Very strict |
| **Violation rate** | Share of tweets with an impossible label combination | Measures whether output is usable as-is |

Plain accuracy per label is misleading here: always answering "not gender hate" would already be about 97.7% accurate. That is why the project uses macro-F1.

## Limitations and responsible use

- **Use it to triage, not to remove.** About 1 in 6 tweets flagged as hate speech is not hate speech (86 of 554 in the best run). Almost half of these false alarms (46.5%) are crude but not hateful, and many others are **political criticism**, so automatic removal could suppress legitimate speech. A human should make the final call.
- **Do not rely on the gender label.** The model misses half of gender-based hate (recall 0.50).
- **The physical label is unstable.** Its F1 is 0.72 on the best run but 0.63 averaged over 4 seeds (std 0.08), with only 31 test examples.
- **Probabilities are over-confident.** Validation loss is lowest after 2–5 epochs and then rises, while F1 keeps improving, so raw probabilities are not well calibrated. To rank the queue, use the predicted severity and target rather than raw probability scores.
- **The flat baseline may be under-trained.** Its best epoch was the last allowed epoch (8) in all 4 seeds, so it might have improved with more epochs. The +2.4-point gap could be somewhat overstated.
- **The contribution of each component is unknown.** The search selected the HS feature gate (gated trials averaged 0.682 validation macro-F1 vs 0.659 without), but those trials used a single seed and changed all other settings at the same time. No component-by-component ablation was run.
- **The data is from one period.** The tweets were collected around 2018, before the 2019 Indonesian election, and many are political. Language and targets change over time, so the model should be re-evaluated before use on current data.
- **Labels are imperfect.** Some near-identical tweets carry different severity labels, and replies lose the context of the tweet they answer.

Section 15 of the notebook discusses each of these points with the supporting numbers.

## Team

| Chrisustomus Boimau | Reuben Zachary Susanto |
| --- | --- |
| EDA | Model design |
| Data preprocessing | Hyperparameter search |
| Data splitting | Training, validation, testing |
| Error analysis | Evaluation |

*Equal contribution.*

## Acknowledgements and references

- **Dataset:** M. O. Ibrohim and I. Budi (2019). *Multi-label Hate Speech and Abusive Language Detection in Indonesian Twitter.* Proceedings of the Third Workshop on Abusive Language Online (ALW3), ACL.
- **Pre-trained model:** B. Wilie et al. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding.* AACL-IJCNLP. Model: `indobenchmark/indobert-base-p1`.
- **Asymmetric Loss:** T. Ridnik et al. (2021). *Asymmetric Loss for Multi-Label Classification.* ICCV.
- **Uncertainty weighting:** A. Kendall, Y. Gal, R. Cipolla (2018). *Multi-Task Learning Using Uncertainty to Weigh Losses.* CVPR.
- **Iterative stratification:** K. Sechidis, G. Tsoumakas, I. Vlahavas (2011). *On the Stratification of Multi-Label Data.* ECML-PKDD. Implementation: `iterative-stratification`.
- Course material: CDS4121 Natural Language Processing, Calvin Institute of Technology (based on the DeepLearning.AI NLP Specialization and Goodfellow, Bengio & Courville, *Deep Learning*).