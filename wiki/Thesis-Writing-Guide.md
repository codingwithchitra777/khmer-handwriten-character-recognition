# Thesis Writing Guide

How to turn this codebase into a document that earns a good grade. The code is
the *evidence*; the thesis is the *argument*.

## The story your thesis tells

> "Classifying EMNIST is easy and already solved. The real challenge is reading
> **real handwriting from a photo**. I built an OCR pipeline, tested it on data I
> collected myself, measured where it fails, and explained why."

That framing — clean benchmark vs messy reality — is what makes it thesis-grade
instead of a tutorial.

## Suggested chapter outline

1. **Introduction** — problem, motivation, why handwriting OCR matters, your
   contribution, scope (and what you deliberately excluded and why).
2. **Background / Related Work** — MNIST/EMNIST, CNNs, (optionally) Transformers,
   existing OCR approaches. Cite the EMNIST paper.
3. **Data** — EMNIST Balanced (47 classes, the orientation quirk), and your
   self-collected real-world test set (how you built it — see
   [Data Collection](Data-Collection.md)).
4. **Method** — the pipeline stage by stage (mirror [Architecture](Architecture.md)):
   preprocessing, segmentation, the CNN, text reconstruction. Include the diagram.
5. **Experiments & Results** — training curves, EMNIST test accuracy, the
   confusion matrix, and the **clean-vs-real CER table**. (Optional: CNN vs ViT.)
6. **Discussion** — *why* the real accuracy drops: segmentation vs recognition vs
   domain shift. Show good and bad `*_debug.png` examples.
7. **Conclusion & Future Work** — what worked, limitations, and next steps
   (cursive handwriting, more data, and — a natural extension — **Khmer script**).
8. **References** and **Appendix** (extra figures, hyperparameters).

## Results to generate and keep (`results/`)

- [ ] Training/validation accuracy curve (log values from `train.py`).
- [ ] EMNIST test accuracy + per-class report.
- [ ] `confusion_matrix.png`.
- [ ] Mean CER on the real test set (clean-vs-real table).
- [ ] 3–5 segmentation debug images (mix of successes and failures).
- [ ] (Optional) CNN vs TinyViT: accuracy, parameter count, training time.

## Framing failures as findings (important!)

A lower real-world accuracy is **not** a failure of the project — it's the
*result* you set out to measure. Examiners reward honest analysis of limitations
far more than an inflated number. Always answer "why did this error happen?"

## Defense demo

Have `streamlit run app/demo.py` ready with a trained model and 2–3 prepared
sample photos. A live "photo → text" demo is memorable and shows the system is
real, not just numbers on a slide.

## Honesty & academic integrity

- Cite EMNIST and any tutorials/papers you build on.
- Report the numbers you actually got, including the disappointing ones.
- Be explicit about scope limits — that's a strength, not a weakness.
