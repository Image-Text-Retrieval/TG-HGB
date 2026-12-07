# TG-HGB: Text-Guided Hierarchical Granular Ball Parsing for Fine-Grained Image-Text Retrieval

![PyTorch](https://img.shields.io/badge/PyTorch-TG--HGB-EE4C2C?logo=pytorch&logoColor=white)
![Backbone](https://img.shields.io/badge/Backbone-CLIP%20ViT--B%2F32-blue)
![Datasets](https://img.shields.io/badge/Datasets-Flickr30K%20%7C%20MSCOCO-brightgreen)

Official PyTorch implementation of **TG-HGB: Text-Guided Hierarchical Granular Ball Parsing for Fine-Grained Image-Text Retrieval**.

**Junhao Tang** · **Cuijin Li** · **Mingyong Li**<sup>*</sup> · **Tiansong Li**<sup>*</sup>  
Chongqing Normal University, Chongqing, China  
\* Corresponding authors

TG-HGB addresses the **cross-modal multi-granularity semantic mismatch** in fine-grained image-text retrieval. Built upon a CLIP dual-encoder backbone, TG-HGB uses multi-view textual semantics to explicitly organize flat visual patches into a coarse-to-fine hierarchy and performs granularity-matched cross-modal supervision while preserving compact embeddings for efficient retrieval.

> **Note:** The current repository is being organized for reproducible research. Version-pinned dependencies, trained checkpoints, and the final citation will be added with the public release.

---

## Overview

TG-HGB contains three main components:

- **HGBP — Hierarchical Granular-Ball Parsing.**  
  Global, Entity, and Background textual semantics guide patch-level priors, coarse routing, and parent-local hierarchical fission, producing coarse Entity balls, Child balls, and a Background ball.

- **TDSA — Type-Aware Decoupled Scale Attention.**  
  Ball-type and semantic-scale embeddings are injected into the Query/Key branches, while the Value branch preserves the original ball content. Type-relation bias and weak Background interaction further model heterogeneous granular-ball relations.

- **GMSA — Granularity-Matched Structured Alignment.**  
  Visual representations are aligned with textual semantics at corresponding granularities. In addition to sentence-level supervision, Child representations are matched with Entity-derived Local Semantic Units during training. Online retrieval still uses compact image and text embeddings.

<!--
Before publishing the repository, place the paper figures at:
assets/TG_HGB_framework.png
assets/fig_bidirectional_retrieval.png
-->

<p align="center">
  <img src="assets/TG_HGB_framework.png" width="98%" alt="TG-HGB framework">
</p>

<p align="center">
  <b>Overview of TG-HGB.</b> HGBP consists of text-guided patch prior, Stage-1 coarse routing, and hierarchical fission under multi-perspective textual guidance, followed by TDSA and GMSA for structured image-text alignment.
</p>

---

## Method Highlights

### 1. Multi-view Semantic Priors

For each image-caption pair, TG-HGB uses four textual representations:

| Text representation | Role |
|---|---|
| Original | Original caption semantics and final retrieval alignment |
| Global | Global image semantics |
| Entity | Foreground/entity semantics and Local Semantic Unit construction |
| Background | Background semantics |

Global, Entity, and Background descriptions are generated offline. Local Semantic Units are derived from contextualized Entity spans and are used only for Child-level supervision during training.

### 2. Hierarchical Granular-Ball Parsing (HGBP)

HGBP converts flat CLIP patch tokens into hierarchical visual semantic units through:

1. **Text-guided patch prior** — predicts Entity and split priors for each visual patch.
2. **Stage-1 coarse routing** — routes patches to \(K_c\) coarse Entity anchors and one Background anchor.
3. **Parent selection** — combines split preference, routing coverage, intra-ball variance, and Entity mismatch.
4. **Hierarchical fission** — selected coarse Parents are locally refined into Child granular balls.
5. **Child-to-Parent refinement** — Child information is consolidated back into the corresponding Parent representation.

### 3. Type-Aware Decoupled Scale Attention (TDSA)

Coarse, Child, and Background granular balls have different semantic types and scales. TDSA introduces:

- ball-type embeddings;
- semantic-scale embeddings;
- learnable type-relation bias;
- weak Background interaction;
- decoupled Query/Key and Value construction.

The resulting hierarchy is pooled into ball-global, coarse, Child, and Background representations.

### 4. Granularity-Matched Structured Alignment (GMSA)

TG-HGB performs structured alignment at corresponding granularities:

$$
\mathbf{z}_{bglo}\leftrightarrow\mathbf{t}^{g}, \qquad
\mathbf{z}_{bc}\leftrightarrow\mathbf{t}^{e}, \qquad
\mathbf{z}_{bb}\leftrightarrow\mathbf{t}^{b}, \qquad
\mathbf{z}_{R}\leftrightarrow\mathbf{t}^{o}.
$$

Child granular balls are additionally aligned with Entity-derived Local Semantic Units during training. The final image representation is compact, so Child-LocalUnit matching does **not** introduce extra online retrieval cost.

---

## Main Results

We evaluate TG-HGB on the standard **Flickr30K 1K** and **MSCOCO 5K** test sets using Recall@K for image-to-text (I2T) and text-to-image (T2I) retrieval. **RSUM** is the sum of the six recall metrics.

<sub>† denotes our fine-tuned CLIP baseline. Backbone variants are specified for methods using different encoder settings. The best overall results are shown in **bold**.</sub>

<table>
<thead>
<tr>
<th rowspan="3">Method</th>
<th colspan="7">Flickr30K (1K)</th>
<th colspan="7">MSCOCO (5K)</th>
</tr>
<tr>
<th colspan="3">I2T</th>
<th colspan="3">T2I</th>
<th rowspan="2">RSUM</th>
<th colspan="3">I2T</th>
<th colspan="3">T2I</th>
<th rowspan="2">RSUM</th>
</tr>
<tr>
<th>R@1</th><th>R@5</th><th>R@10</th>
<th>R@1</th><th>R@5</th><th>R@10</th>
<th>R@1</th><th>R@5</th><th>R@10</th>
<th>R@1</th><th>R@5</th><th>R@10</th>
</tr>
</thead>
<tbody>

<tr><td colspan="15"><em>(A) Representative Image–Text Matching Methods</em></td></tr>
<tr>
<td>SCAN<sub>2018</sub></td>
<td>67.4</td><td>90.3</td><td>95.8</td>
<td>48.6</td><td>77.7</td><td>85.2</td><td>465.0</td>
<td>50.4</td><td>82.2</td><td>90.0</td>
<td>38.6</td><td>69.3</td><td>80.4</td><td>410.9</td>
</tr>
<tr>
<td>NAAF<sub>2022</sub></td>
<td>81.9</td><td>96.1</td><td>98.3</td>
<td>61.0</td><td>85.3</td><td>90.6</td><td>513.2</td>
<td>58.9</td><td>85.2</td><td>92.0</td>
<td>42.5</td><td>70.9</td><td>81.4</td><td>430.9</td>
</tr>
<tr>
<td>USER<sub>2024</sub></td>
<td>86.3</td><td>97.6</td><td>99.4</td>
<td>69.5</td><td>91.0</td><td>94.4</td><td>538.1</td>
<td>67.6</td><td>88.4</td><td>93.5</td>
<td>47.7</td><td>75.1</td><td>83.7</td><td>456.0</td>
</tr>
<tr><td colspan="15"><em>(B) Recent Fine-grained / Multi-granularity Methods</em></td></tr>
<tr>
<td>CHAN<sub>2023</sub></td>
<td>80.6</td><td>96.1</td><td>97.8</td>
<td>63.9</td><td>87.5</td><td>92.6</td><td>518.5</td>
<td>59.8</td><td>87.2</td><td>93.3</td>
<td>44.9</td><td>74.5</td><td>84.2</td><td>443.9</td>
</tr>
<tr>
<td>HREM<sub>2023</sub></td>
<td>83.3</td><td>96.0</td><td>98.1</td>
<td>63.5</td><td>87.1</td><td>92.4</td><td>520.4</td>
<td>61.8</td><td>87.0</td><td>93.2</td>
<td>44.0</td><td>73.7</td><td>83.4</td><td>443.1</td>
</tr>
<tr>
<td>PASE<sub>2025</sub></td>
<td>85.8</td><td>96.3</td><td>98.8</td>
<td>63.8</td><td>87.9</td><td>92.6</td><td>525.2</td>
<td>64.4</td><td>88.4</td><td>93.8</td>
<td>45.0</td><td>74.3</td><td>83.9</td><td>449.8</td>
</tr>
<tr>
<td>AVSE<sub>2025</sub></td>
<td>80.3</td><td>96.4</td><td>98.7</td>
<td>67.9</td><td>91.2</td><td>94.7</td><td>529.2</td>
<td>61.2</td><td>86.8</td><td>93.2</td>
<td>46.2</td><td>75.9</td><td>85.0</td><td>448.3</td>
</tr>
<tr>
<td>D2S-VSE<sub>2025</sub></td>
<td>84.1</td><td>97.5</td><td>99.1</td>
<td>70.3</td><td>91.6</td><td>95.3</td><td>537.9</td>
<td>60.6</td><td>86.5</td><td>93.2</td>
<td>46.8</td><td>76.4</td><td>85.7</td><td>449.1</td>
</tr>
<tr>
<td>AAHR<sub>2025</sub></td>
<td>89.0</td><td>98.7</td><td>99.4</td>
<td>72.9</td><td>92.4</td><td>95.7</td><td>548.1</td>
<td>66.6</td><td>89.8</td><td>94.7</td>
<td>49.0</td><td>77.3</td><td>86.2</td><td>463.4</td>
</tr>
<tr>
<td>M-STAR<sub>2026</sub> (Swin-L)</td>
<td>88.7</td><td>98.7</td><td><strong>99.8</strong></td>
<td>75.8</td><td>93.5</td><td>96.1</td><td>552.5</td>
<td>66.5</td><td>88.8</td><td>93.9</td>
<td>50.8</td><td>76.7</td><td>85.2</td><td>461.7</td>
</tr>
<tr>
<td>OKP<sub>2026</sub></td>
<td>90.3</td><td>98.8</td><td>99.6</td>
<td>74.3</td><td>92.8</td><td>96.8</td><td>552.6</td>
<td>64.1</td><td>85.2</td><td>91.7</td>
<td>49.3</td><td>73.8</td><td>84.7</td><td>448.8</td>
</tr>
<tr><td colspan="15"><em>(C) CLIP ViT-B/32-based Methods</em></td></tr>
<tr>
<td>APSE-IPIK<sub>2025</sub></td>
<td>86.3</td><td>97.6</td><td>99.4</td>
<td>72.0</td><td>92.5</td><td>95.1</td><td>542.9</td>
<td>59.1</td><td>85.7</td><td>94.6</td>
<td>45.1</td><td>72.8</td><td>82.5</td><td>439.8</td>
</tr>
<tr>
<td>EvdCLIP<sub>2025</sub> (L400M)</td>
<td><strong>90.7</strong></td><td>99.1</td><td>99.5</td>
<td>75.6</td><td>93.5</td><td>96.5</td><td>554.9</td>
<td>66.8</td><td>86.8</td><td>92.6</td>
<td>49.5</td><td>75.8</td><td>84.5</td><td>456.0</td>
</tr>
<tr>
<td>CLIP+VSD<sub>2025</sub> (MiniCPM)</td>
<td>90.2</td><td>98.6</td><td>99.7</td>
<td><strong>77.9</strong></td><td>93.9</td><td>96.4</td><td>556.7</td>
<td>67.8</td><td>88.7</td><td>94.1</td>
<td><strong>51.5</strong></td><td>77.8</td><td>85.8</td><td>465.8</td>
</tr>
<tr>
<td>CLIP<sup>†</sup><sub>2021</sub></td>
<td>87.4</td><td>97.7</td><td>99.2</td>
<td>70.9</td><td>91.7</td><td>95.6</td><td>542.5</td>
<td>65.0</td><td>86.4</td><td>92.4</td>
<td>47.3</td><td>74.6</td><td>83.8</td><td>449.5</td>
</tr>
<tr>
<td><strong>+ TG-HGB (ours)</strong></td>
<td>90.5</td><td><strong>99.5</strong></td><td><strong>99.8</strong></td>
<td>77.3</td><td><strong>94.3</strong></td><td><strong>97.6</strong></td><td><strong>559.1</strong></td>
<td><strong>70.1</strong></td><td><strong>89.9</strong></td><td><strong>95.0</strong></td>
<td><strong>51.5</strong></td><td><strong>78.3</strong></td><td><strong>87.0</strong></td><td><strong>471.8</strong></td>
</tr>

</tbody>
</table>

Among the methods compared in Table 1 of the original manuscript, TG-HGB achieves the highest **RSUM** on both Flickr30K (**559.1**) and MSCOCO (**471.8**), with the best or tied-best I2T R@5/R@10 and T2I R@5/R@10 on Flickr30K and all six recall metrics on MSCOCO. Compared with APSE-IPIK, TG-HGB improves RSUM by **16.2 / 32.0** points on Flickr30K / MSCOCO, respectively. Under the same CLIP ViT-B/32 backbone, the corresponding improvements over the fine-tuned CLIP baseline and CLIP+VSD are **16.6 / 22.3** and **2.4 / 6.0** points, respectively.

---

## Ablation Studies

### Major Components on MSCOCO

**Ablation study on the MSCOCO 5K test split.**

<table>
<thead>
<tr>
<th rowspan="2">Variant</th>
<th colspan="4">Components</th>
<th colspan="2">R@1</th>
<th rowspan="2">RSUM</th>
</tr>
<tr>
<th>Coarse</th><th>Fiss.</th><th>TDSA</th><th>GMSA</th>
<th>I2T</th><th>T2I</th>
</tr>
</thead>
<tbody>
<tr>
<td>CLIP<sup>†</sup></td>
<td></td><td></td><td></td><td></td>
<td>65.0</td><td>47.3</td><td>449.5</td>
</tr>
<tr>
<td>w/o Fission</td>
<td>✓</td><td></td><td>✓</td><td>✓</td>
<td>67.1</td><td>48.8</td><td>458.3</td>
</tr>
<tr>
<td>w/o TDSA</td>
<td>✓</td><td>✓</td><td></td><td>✓</td>
<td>66.6</td><td>48.6</td><td>456.1</td>
</tr>
<tr>
<td>w/o GMSA</td>
<td>✓</td><td>✓</td><td>✓</td><td></td>
<td>64.0</td><td>47.4</td><td>449.4</td>
</tr>
<tr>
<td><strong>TG-HGB</strong></td>
<td>✓</td><td>✓</td><td>✓</td><td>✓</td>
<td><strong>70.1</strong></td><td><strong>51.5</strong></td><td><strong>471.8</strong></td>
</tr>
</tbody>
</table>

Removing hierarchical fission and TDSA reduces RSUM by **13.5** and **15.7** points, respectively, while removing GMSA causes the largest drop of **22.4** points, confirming their complementary roles in hierarchical visual modeling, type-aware scale interaction, and granularity-matched alignment.

### Hierarchical Design Analysis on Flickr30K

**Ablation of hierarchical design choices on Flickr30K.**

| Variant | I2T R@1 | T2I R@1 | RSUM | ΔRSUM |
|---|---:|---:|---:|---:|
| w/o Split Norm. | 90.3 | 76.7 | 556.8 | -2.3 |
| w/o C2P Refine. | **91.0** | 77.1 | 558.2 | -0.9 |
| w/o Child–LU Align. | 90.5 | 76.5 | 557.0 | -2.1 |
| **TG-HGB** | 90.5 | **77.3** | **559.1** | -- |

Removing split normalization, Child-to-Parent refinement, and Child–LocalUnit alignment reduces RSUM by **2.3**, **0.9**, and **2.1** points, respectively. This verifies the effectiveness of normalized local fission, hierarchical Parent–Child consolidation, and local semantic supervision.

Detailed experiment records currently available in this repository:

- [`ablation/f30k.md`](ablation/f30k.md)
- [`ablation/coco.md`](ablation/coco.md)

---

## Additional Experimental Analysis

The following analyses were conducted on the Flickr30K 1K test split using the original manuscript's frozen TG-HGB checkpoint (1,000 images and 5,000 captions). No retraining or modification of the original model was performed. These results supplement, rather than replace, the original manuscript's tables. All six final recall values reproduce the archived results (RSUM 559.06, rounded to 559.1 in the paper), with a maximum absolute difference of 3.13 × 10⁻⁷ across five million archived similarities.

### Global–Hierarchical Complementarity Analysis

All three representations are extracted from the same trained model and use identical text embeddings and the same retrieval protocol.

| Visual representation | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 | RSUM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Global-only | 83.80 | 96.70 | 98.50 | 70.88 | 92.04 | 95.70 | 537.62 |
| Hierarchy-only | 84.80 | 97.40 | 98.80 | 69.14 | 90.28 | 94.32 | 534.74 |
| **TG-HGB (Full)** | **90.50** | **99.50** | **99.80** | **77.34** | **94.34** | **97.58** | **559.06** |

The fused representation improves RSUM by **21.44** and **24.32** points over the global-only and hierarchy-only representations, respectively. HGBP and TDSA remain active during image encoding; cached retrieval uses compact embeddings without recomputing the hierarchy.

### Fusion Coefficient Analysis

The effective fusion coefficient is estimated from the cached global, hierarchical, and final embeddings using the original normalized residual fusion. All settings below use the same frozen checkpoint and change only the fusion coefficient.

| Fusion setting | I2T R@1 | T2I R@1 | RSUM |
|---|---:|---:|---:|
| Global-only (δ = 0) | 83.80 | 70.88 | 537.62 |
| Equal-weight fusion (δ = 1) | 90.40 | 76.30 | 556.62 |
| **Original fusion (δ ≈ 0.621738)** | **90.50** | **77.34** | **559.06** |

### Retrieval Correction Analysis

Top-1 transitions from Global-only to TG-HGB are measured over all test queries. Corrected queries change from incorrect to correct; degraded queries change from correct to incorrect.

| Direction | Queries | Corrected | Degraded | Net gain | ΔR@1 (percentage points) |
|---|---:|---:|---:|---:|---:|
| I2T | 1,000 | 96 | 29 | +67 | +6.70 |
| T2I | 5,000 | 509 | 186 | +323 | +6.46 |

### Accuracy–Efficiency Analysis

| Metric | Global-only | Hierarchy-only | TG-HGB (Full) |
|---|---:|---:|---:|
| RSUM | 537.62 | 534.74 | **559.06** |
| Image encoding (ms/image, batch 128) | 1.301 | 4.403 | 4.414 |
| Text encoding (ms/text, batch 1) | 5.274 | 5.274 | 5.274 |
| Cached Top-10 search (ms/query, batch 1) | 0.155 | 0.165 | 0.158 |
| End-to-end online T2I (ms/query, batch 1) | 5.464 | 5.675 | 5.484 |

Measurements were conducted on one NVIDIA GeForce RTX 4060 Ti using FP32, PyTorch 2.2.2 and CUDA 11.8. The full model contains 157.99M parameters and produces 512-dimensional embeddings. Cached Top-10 search uses a gallery of 1,000 images. End-to-end online T2I includes query tokenization, text encoding, normalization and cached search. Offline image encoding includes the encoding of pretokenized auxiliary descriptions for the hierarchical and fused branches, but excludes image decoding/transformation, auxiliary-description tokenization, and description generation. Description generation is additional offline preprocessing with unmeasured latency. These are within-model branch comparisons, not cross-method efficiency comparisons.

The original component ablations are reported above. The additional frozen analyses demonstrate the contribution of the learned hierarchical representation to the final embedding; they do not replace capacity-matched training controls or multi-seed evaluations.

---

## Qualitative Results

<p align="center">
  <img src="assets/fig_bidirectional_retrieval.png" width="75%" alt="Bidirectional retrieval visualization">
</p>

<p align="center">
  <b>Qualitative comparison on Flickr30K.</b> APSE-IPIK vs. TG-HGB for bidirectional image-text retrieval. Green text or borders indicate ground-truth results, while red denotes incorrect results.
</p>

TG-HGB promotes the ground-truth match from **Rank 2 to Rank 1** in both retrieval directions in the illustrated cases, demonstrating improved fine-grained discrimination.

---

## Experimental Settings

The main experiments use the following settings:

| Setting | Value |
|---|---|
| Backbone | CLIP ViT-B/32 |
| Optimizer | AdamW |
| Effective batch size | 128 |
| Backbone learning rate | \(1\times10^{-6}\) |
| New-module learning rate | \(1\times10^{-5}\) |
| Weight decay | 0.2 |
| Number of coarse anchors \(K_c\) | 6 |
| Selected Parents \(K_p\) | 3 |
| Children per Parent \(C\) | 2 |
| Refinement budget \(\rho_0\) | 0.25 |

The current implementation supports both Flickr30K and MSCOCO through `F30kDataModule` and `MscocoDataModule`.

---

## Repository Structure

```text
TG_HGB/
├── README.md
├── .gitignore
│
├── assets/                         # README figures
│   ├── TG_HGB_framework.png
│   └── fig_bidirectional_retrieval.png
│
├── ablation/
│   ├── f30k.md
│   ├── coco.md
│   ├── f30k/
│   └── coco/
│
└── src/
    ├── Prompt.py
    ├── attention_patch.py
    ├── clip_encoders.py
    ├── config.py
    ├── data.py
    ├── dist_utils.py
    ├── evaluation.py
    ├── granular_ball.py
    ├── meter_utils.py
    ├── modal.py
    ├── my_metrics.py
    ├── objectives.py
    └── run.py
```

---

## Preparation

### Environment

The current implementation uses the following core libraries:

- PyTorch
- torchvision
- PyTorch Lightning
- Sacred
- OpenAI CLIP
- Transformers
- pycocotools
- NLTK
- NumPy
- pandas
- Pillow
- matplotlib
- tenacity
- six

> **Important:** `src/run.py` currently uses the legacy PyTorch Lightning `Trainer` API (for example, `gpus` and `distributed_backend`). For strict reproducibility, we recommend using the same version-pinned environment as the experiments. A complete `requirements.txt` should be provided before the final public release.

### CLIP Backbone

Download the pretrained **CLIP ViT-B/32** checkpoint and specify its local path through:

```text
clip_model_path=/path/to/ViT-B-32.pt
```

Do not keep machine-specific absolute paths in `src/config.py` when releasing the repository.

---

## Data Preparation

The code expects `data_root` to point to the parent directory containing the dataset folders.

A recommended layout is:

```text
datasets/
├── f30k/
│   ├── images/
│   │   ├── *.jpg
│   │   └── ...
│   ├── annotations.csv
│   └── f30k_apse_blip2.jsonl
│
└── coco/
    ├── images/
    │   ├── train2014/
    │   └── val2014/
    ├── annotations/
    │   ├── captions_train2014.json
    │   ├── captions_val2014.json
    │   ├── coco_train_ids.npy
    │   ├── coco_val_ids_5cap.npy
    │   ├── coco_test_ids_5cap.npy
    │   └── coco_restval_ids.npy
    └── coco_apse_blip2.jsonl
```

### Multi-perspective Textual Descriptions

The repository provides the [APSE-IPIK](https://github.com/nynu-BDAI/APSE-IPIK) BLIP-2 training description caches in [`f30k.tar.gz`](f30k.tar.gz) and [`coco.tar.gz`](coco.tar.gz). These caches contain image-level Global, Background, and Entity descriptions generated using BLIP-2 (`Salesforce/blip2-flan-t5-xl`).

Use `prepare_apse_blip2_jsonl.py` to convert the original caches into the JSONL format required by TG-HGB. The archives cover the training splits only. Validation and test descriptions must be prepared separately using image-conditioned generation without paired ground-truth captions. Ensure that the resulting JSONL files cover all required splits before training or evaluation.

During retrieval evaluation, the image-derived Global description is used as the routing guide (`eval_use_global_as_guide=True`), while original captions are independently encoded as retrieval texts.

TG-HGB uses **offline pre-generated Global / Background / Entity descriptions** during training and evaluation. The JSONL path can be specified explicitly using:

```text
f30k_decoupled_jsonl=/path/to/f30k_apse_blip2.jsonl
coco_decoupled_jsonl=/path/to/coco_apse_blip2.jsonl
```

---

## Training

The training entry point is `src/run.py`, which uses Sacred configuration.

### Flickr30K

```bash
python src/run.py with \
    datasets=f30k \
    data_root=/path/to/datasets \
    clip_model_path=/path/to/ViT-B-32.pt \
    f30k_decoupled_jsonl=/path/to/f30k_apse_blip2.jsonl \
    log_dir=./logs \
    per_gpu_batchsize=128 \
    num_gpus=1
```

### MSCOCO

```bash
python src/run.py with \
    datasets=coco \
    data_root=/path/to/datasets \
    clip_model_path=/path/to/ViT-B-32.pt \
    coco_decoupled_jsonl=/path/to/coco_apse_blip2.jsonl \
    log_dir=./logs \
    per_gpu_batchsize=128 \
    num_gpus=1
```

Adjust `per_gpu_batchsize` and `num_gpus` according to the available hardware while keeping the effective batch size consistent with the experimental setting when reproducing the reported results.

Training checkpoints are stored under:

```text
<log_dir>/<run_name>/checkpoints/
```

The current training code also saves the final model state to:

```text
<log_dir>/<run_name>/<dataset>_model.ckpt
```

---

## Evaluation

Set `test_only=True` and provide a complete TG-HGB checkpoint.

### Flickr30K

```bash
python src/run.py with \
    test_only=True \
    datasets=f30k \
    eval_split=test \
    data_root=/path/to/datasets \
    clip_model_path=/path/to/ViT-B-32.pt \
    f30k_decoupled_jsonl=/path/to/f30k_apse_blip2.jsonl \
    checkpoint=/path/to/tg_hgb_f30k.ckpt
```

### MSCOCO

```bash
python src/run.py with \
    test_only=True \
    datasets=coco \
    eval_split=test \
    data_root=/path/to/datasets \
    clip_model_path=/path/to/ViT-B-32.pt \
    coco_decoupled_jsonl=/path/to/coco_apse_blip2.jsonl \
    checkpoint=/path/to/tg_hgb_coco.ckpt
```

The evaluation reports bidirectional retrieval performance for image-to-text and text-to-image retrieval.

---

## Checkpoints

Pretrained TG-HGB checkpoints used to reproduce the main results are available in the GitHub Release [`v0.1-checkpoints`](https://github.com/Image-Text-Retrieval/TG_HGB/releases/tag/v0.1-checkpoints).

| Dataset | Checkpoint | Test Split | RSUM |
|---|---|---|---:|
| Flickr30K | [Download](https://github.com/Image-Text-Retrieval/TG-HGB/releases/download/v0.1-checkpoints/tg_hgb_f30k.ckpt) | Flickr30K 1K | 559.1 |
| MSCOCO | [Download](https://github.com/Image-Text-Retrieval/TG-HGB/releases/download/v0.1-checkpoints/tg_hgb_coco.ckpt) | MSCOCO 5K | 471.8 |

> The released checkpoints correspond to the models used for the main results reported in the paper.
---

## Citation

If you find TG-HGB useful for your research, please consider giving this repository a star ⭐.

The final BibTeX citation will be added after publication.

---

## Acknowledgements

TG-HGB is built upon the CLIP dual-encoder framework. The multi-view text construction follows the semantic decomposition setting used in APSE-IPIK. We also thank the authors of the image-text retrieval and granular-ball computing methods referenced in our paper for their valuable contributions to the community.

---

## Contact

For questions about the code or experiments, please open an issue in this repository.
