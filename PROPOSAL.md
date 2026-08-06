# Thesis Proposal — Handwritten Khmer Text-Line Recognition with a Stacking-Aware CNN–Attention Model

**Author:** codingwithchitra777 · **Institution:** Royal University of Phnom Penh (RUPP)
**Program:** Undergraduate thesis · **Draft:** v1 (proposal)

---

## Abstract

Optical Character Recognition (OCR) for the **Khmer script** remains a hard, low-resource
problem. Khmer is an *abugida*: characters combine a base consonant with **subscript
consonants (`coeng`)** stacked *below* the base and vowel signs attached *above, below,
left, and right*. This 2-D stacking violates the left-to-right assumption that most
OCR models are built on, and public handwritten Khmer data is scarce. This thesis
proposes a **handwritten Khmer text-line recognizer** and compares three existing
deep-learning approaches — a **CRNN (CTC)** baseline, an **attention-based Seq2Seq**
model, and a **pretrained Transformer (TrOCR)**. We then propose a **customized
Stacking-Aware CNN–Attention model** whose attention head explicitly reads Khmer's
three vertical composition zones (above / base / below). The central hypothesis: a
lightweight, structure-aware model can approach Transformer-level accuracy at a
fraction of the data and compute required for a low-resource language.

---

## 1. Introduction & Motivation

Khmer is the official language of Cambodia, written by ~16 million people, yet it is
severely **under-served by OCR** compared to Latin, Chinese, or Arabic scripts.
Digitizing Khmer handwriting — historical palm-leaf manuscripts, government forms,
student notes — would unlock archives and services, but off-the-shelf OCR engines
(Tesseract, cloud APIs) perform poorly on **handwritten** Khmer.

Three properties make Khmer uniquely difficult:

1. **Vertical stacking (`coeng`).** A subscript consonant is written *beneath* its base,
   creating a two-level glyph cluster. A purely horizontal reader cannot represent this.
2. **Multi-position vowels.** Dependent vowel signs attach above, below, before, or
   after the consonant — sometimes several at once — so one "column" of the image can
   encode several Unicode code points in a non-linear order.
3. **No spaces between words.** Khmer uses spaces only to separate phrases/clauses, so
   word boundaries must be inferred — line-level recognition is more natural than
   word-level.

This proposal builds directly on a working **Latin/EMNIST OCR pipeline** already
implemented in this repository (a CNN recognizer reaching 89.1% test accuracy on
EMNIST Balanced, wrapped in a `photo → preprocess → segment → recognize → text`
pipeline). The Khmer work reuses that engineering foundation and its data-collection
method, while replacing the flat character classifier with a **stacking-aware,
sequence-level model** suited to the script.

---

## 2. Problem Statement & Research Questions

**Problem.** Given a cropped image of a single line of **handwritten Khmer text**,
output the correct **Unicode character sequence**, correctly ordering base consonants,
`coeng` subscripts, and vowel signs.

**Research questions.**

- **RQ1.** How do the three dominant OCR paradigms — CRNN/CTC, attention Seq2Seq, and
  pretrained Transformer — compare on handwritten Khmer lines in **accuracy (CER/WER)**,
  **data efficiency**, and **compute cost**?
- **RQ2.** Does adding an **explicit stacking-aware attention mechanism** (attending to
  above/base/below zones) improve recognition of `coeng` and stacked-vowel clusters
  over a flat sequence model?
- **RQ3.** Can **transfer learning** (from a Latin CNN backbone) plus **synthetic Khmer
  text** pretraining offset the shortage of real handwritten Khmer data?

---

## 3. Objectives & Scope

**Objectives.**
1. Assemble a handwritten Khmer text-line dataset (public + synthetic + a small
   self-collected set) with Unicode ground truth.
2. Implement and fairly compare the three baseline models.
3. Design, implement, and evaluate the custom Stacking-Aware CNN–Attention model.
4. Report CER/WER, an ablation of the stacking module, and an error analysis focused
   on `coeng`/vowel confusions.

**In scope:** *handwritten* Khmer, **text-line** input (one line per image), Unicode
sequence output, offline recognition.

**Out of scope (stated to defend the boundary):** printed Khmer OCR (already fairly
solved), full-page layout analysis and line segmentation from full pages, scene-text
(photographed signage), and real-time/online stroke recognition.

---

## 4. Literature Review — Comparison of Three Existing Models

We compare the three architectures that dominate sequence-level handwritten OCR. All
three are **real, published** approaches (Khmer-specific where available).

### 4.1 Model A — CRNN (CNN + BiLSTM + CTC)

The classic image-to-sequence OCR network (Shi, Bai & Yao, 2017): a CNN extracts a
horizontal sequence of feature columns, a BiLSTM models left-to-right context, and a
**CTC** loss aligns predictions to the label without needing per-character boxes.
Simple, fast, and the standard OCR baseline. **Weakness for Khmer:** CTC assumes a
strictly horizontal, monotonic reading order, so it cannot cleanly represent a base and
its `coeng` occupying the *same* horizontal position at *different heights*.

### 4.2 Model B — Attention-based Seq2Seq (Khmer-specific)

Buoy, Kor & Taing (2021) built an **end-to-end Khmer OCR** using a residual-CNN + GRU
encoder and an **attention decoder** that adaptively selects parts of the input image
while emitting each target character. Attention removes CTC's rigid alignment and
handles variable-length output. **Weakness for Khmer:** the attention is *unstructured*
— it must learn 2-D stacking implicitly from data, which is costly when handwritten
Khmer data is scarce.

### 4.3 Model C — Pretrained Transformer (TrOCR)

TrOCR (Li et al., 2021; adapted to Khmer handwriting, 2024) pairs a ViT image encoder
with a Transformer text decoder, leveraging large-scale pretraining. It achieves
**state-of-the-art** accuracy when enough data/compute exist. **Weakness for Khmer:**
it is very large and **data/compute hungry**; fine-tuning it well on a genuinely
low-resource script is difficult and expensive — a poor fit for a beginner thesis or a
Cambodian-lab compute budget.

### 4.4 Comparison summary

| Axis | A — CRNN (CTC) | B — Seq2Seq + Attention | C — TrOCR (Transformer) |
|------|----------------|--------------------------|--------------------------|
| Reading model | 1-D horizontal frames | attention over CNN features | ViT encoder + text decoder |
| Handles stacking (`coeng`/vowels) | ✗ poor (monotonic) | ~ partial (learned) | ~ partial (learned, if data allows) |
| Data requirement | low–medium | medium–high | **very high** |
| Compute cost | low | medium | **high** |
| Typical accuracy | good | better | **best (with data)** |
| Fit for low-resource Khmer | limited by stacking | reasonable | expensive/impractical |
| Khmer precedent | general OCR standard | Buoy et al. 2021 | Khmer-TrOCR 2024 |

**Gap identified.** None of the three *explicitly* models Khmer's vertical composition;
B and C hope to learn it from data they don't have enough of. This motivates a model
that **bakes the script's structure into the architecture** so it needs less data.

---

## 5. Proposed Method — Stacking-Aware CNN–Attention Model

The contribution sits **between CRNN (too flat) and TrOCR (too heavy)**: a lightweight,
**structure-aware** recognizer.

```
line image
   │
   ▼
[ CNN backbone ]  ──► shared visual feature map  (initialized via transfer
   │                                               learning from the Latin CNN)
   ▼
[ Zone-Aware Attention head ]
   ├─ ABOVE-zone attention  → vowel signs written above the base
   ├─ BASE-zone attention   → the main consonant row
   └─ BELOW-zone attention  → coeng subscripts written under the base
   │   (three attention streams over the same features, fused per column)
   ▼
[ Attention decoder (GRU/Transformer-lite) ]  ──► Unicode sequence
   │                                              in canonical storage order
   ▼
[ optional Khmer n-gram / language-model rescoring ]  ──► final text
```

**Key ideas.**

- **Zone-aware attention (the novelty).** Instead of one attention distribution over a
  flattened horizontal sequence, the head maintains **three vertically-specialised
  attention streams** (above / base / below). Each column of the line is decomposed
  into its composition zones before decoding, giving the model an explicit inductive
  bias for `coeng` and stacked vowels — the thing baselines must learn blindly.
- **Canonical-order decoder.** The decoder emits code points in Unicode **storage
  order** (base → coeng → vowel), so visually stacked clusters serialise correctly.
- **Transfer learning.** The CNN backbone is initialised from the **already-trained
  Latin CNN** in this repo, giving useful low-level stroke features for free.
- **Synthetic pretraining.** Render large volumes of **synthetic Khmer text** (fonts +
  augmentation) to pretrain, then fine-tune on limited real handwriting — the standard
  low-resource OCR recipe.

**Central claim (to be tested):** the zone-aware bias lets a small model **approach
TrOCR-level CER using far less data and compute**, and an **ablation** (removing the
zone attention) will quantify how much the stacking module contributes.

---

## 6. Dataset & Data Collection

| Source | Role | Notes |
|--------|------|-------|
| **SleukRith Set** (Valy et al., 2017) | primary real data | 657 palm-leaf pages; isolated chars, **words, and lines** with Unicode ground truth |
| **Synthetic Khmer text** | pretraining | render Unicode strings in multiple Khmer fonts + augmentation (blur, warp, noise) |
| **Self-collected handwriting** | small modern test set | reuse this repo's collection method (template → photograph → label) for contemporary handwriting |

Ground truth is stored as `image_path → Unicode line` pairs. Normalisation must respect
Khmer Unicode ordering so that visually-stacked glyphs map to a canonical code-point
sequence. Ethics/consent for self-collected data follow the repo's existing
`data/real/CONSENT.md` (anonymous, handwriting only).

---

## 7. Evaluation Plan

- **Primary metrics:** **Character Error Rate (CER)** and **Word Error Rate (WER)**,
  computed on Unicode code points (edit distance ÷ reference length).
- **Baselines:** train/evaluate Models A, B, C and the custom model on the **same**
  splits for a fair comparison.
- **Ablation:** custom model **with vs without** the zone-aware attention, to isolate
  its contribution (answers RQ2).
- **Data-efficiency curve:** accuracy vs training-set size, to test the low-resource
  claim (answers RQ3).
- **Error analysis:** confusion focused on `coeng` vs base, stacked-vowel ordering, and
  visually similar consonants — with example crops (good and bad).

**Success criterion:** the custom model achieves CER competitive with the Seq2Seq/TrOCR
baselines while using materially less data/compute; the ablation shows the stacking
module gives a measurable CER reduction on `coeng`/vowel-heavy lines.

---

## 8. Timeline (~6 months)

| Month | Milestone |
|-------|-----------|
| 1 | Literature review; obtain SleukRith; build synthetic Khmer text generator |
| 2 | Data pipeline: Unicode-correct ground truth, splits, augmentation |
| 3 | Implement + train **Baseline A (CRNN/CTC)** and **B (Seq2Seq+Attention)** |
| 4 | Implement + evaluate **Baseline C (TrOCR fine-tune)**; lock comparison harness |
| 5 | Build **custom Stacking-Aware model**; transfer learning + synthetic pretraining |
| 6 | Ablation + data-efficiency experiments; error analysis; write-up & defense |

---

## 9. Expected Contributions

1. A **fair, reproducible comparison** of the three dominant OCR paradigms on
   *handwritten Khmer text lines* (most prior Khmer work is on printed text or palm-leaf).
2. A **novel stacking-aware attention** mechanism that encodes Khmer's abugida structure
   as an architectural inductive bias.
3. Evidence on whether **structure + transfer learning + synthetic data** can beat brute
   scale for a low-resource script — useful beyond Khmer (Thai, Lao, Balinese are similar).

---

## 10. Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Scarce real handwritten Khmer data | synthetic pretraining + transfer learning + small self-collected set |
| Unicode ordering / normalisation bugs | canonical-order decoding; unit tests on known clusters |
| Zone-attention doesn't help | the **ablation is still a valid, publishable finding** (negative results count) |
| TrOCR too heavy for available GPUs | use a smaller pretrained variant or reduced fine-tuning; document the compute boundary |
| Scope creep (full-page layout) | fixed to **single line in → text out**; segmentation from pages is future work |

---

## 11. References

1. Valy, D., Verleysen, M., Chhun, S., & Burie, J.-C. (2017). *A New Khmer Palm Leaf
   Manuscript Dataset for Document Analysis and Recognition: SleukRith Set.* HIP 2017.
   https://www.researchgate.net/publication/322236154
2. Buoy, R., Kor, S., & Taing, N. (2021). *An End-to-End Khmer Optical Character
   Recognition using Sequence-to-Sequence with Attention.* arXiv:2106.10875.
   https://arxiv.org/abs/2106.10875
3. Li, M., et al. (2021). *TrOCR: Transformer-based Optical Character Recognition with
   Pre-trained Models.* arXiv:2109.10282. (Khmer handwritten adaptation, 2024:
   https://www.researchgate.net/publication/385417010 )
4. Shi, B., Bai, X., & Yao, C. (2017). *An End-to-End Trainable Neural Network for
   Image-based Sequence Recognition and Its Application to Scene Text Recognition (CRNN).*
   IEEE TPAMI. https://arxiv.org/abs/1507.05717
5. *A compact deep learning model for Khmer handwritten text recognition* (~94.85% on
   Khmer consonants). https://pdfs.semanticscholar.org/5ebc/b743161c936bef5a41cae44cfc94a4c6e888.pdf
6. Keo, S., et al. (2024). *State-of-the-Art Khmer Text Recognition Using Deep Learning
   Models.* ACET 2024. https://l3i.univ-larochelle.fr/app/uploads/sites/12/2025/07/ACET2024.pdf
7. *KhmerST: A Low-Resource Khmer Scene Text Detection and Recognition Benchmark* (2024).
   https://arxiv.org/pdf/2410.18277

> **Note:** This is a *proposal*. Reported accuracy figures are cited from the
> literature, not reproduced here; actual Khmer model training is the thesis work to
> follow. Verify each reference's full bibliographic details before final submission.
