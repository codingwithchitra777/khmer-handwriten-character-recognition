# Project Wiki — Handwritten Character Recognition (OCR)

Welcome! This wiki is the guidebook for the thesis project. It explains **what**
the project does, **how** each part works, and **how to run it** — written for a
beginner.

> These pages are plain Markdown. You can read them here, or copy them into the
> GitHub **Wiki** tab of the repository (each file becomes one wiki page).

## One-paragraph summary

We build a small **OCR system** that reads a photo of spaced handwritten
characters and outputs text. A CNN is trained on the clean **EMNIST** dataset,
and the full pipeline is then tested on **real photos we collect ourselves**.
The gap between clean and real accuracy is the thesis's main finding.

```
photo → preprocess → segment → recognize (CNN) → text
```

## Table of contents

| Page | What's inside |
|------|---------------|
| [Getting Started](Getting-Started.md) | Install, train, run — step by step |
| [Architecture](Architecture.md) | How the whole pipeline fits together |
| [Dataset: EMNIST](Dataset-EMNIST.md) | What EMNIST is + the orientation quirk |
| [Model & Training](Model-and-Training.md) | The CNN, the ViT, how training works |
| [Data Collection](Data-Collection.md) | How to build the real-world test set |
| [Evaluation](Evaluation.md) | Accuracy, confusion matrix, CER |
| [Troubleshooting](Troubleshooting.md) | Common errors and fixes |
| [Thesis Writing Guide](Thesis-Writing-Guide.md) | How to turn this into a defensible thesis |

## Project status

Scaffolding complete: all source modules exist and compile. Next milestone is
training the first CNN baseline on EMNIST (see [Getting Started](Getting-Started.md)).

## Scope reminder

**In scope:** separated / spaced handwritten characters, Latin letters + digits
(EMNIST). **Out of scope:** cursive/connected handwriting, full-page layout,
Khmer script. Keeping this boundary is what makes the project finishable.
