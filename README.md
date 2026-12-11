# Detecting Malaria Parasites with Classical Image Processing

A malaria parasite detector built **without deep learning**. It uses colour-space analysis, adaptive thresholding, morphological operations and connected-component analysis to find stained parasites in blood cell images, then classifies cells with a tuned rule and a Random Forest. The results are compared with a fine-tuned ResNet-18 on **exactly the same leakage-free test set**.

**Main finding:** hand-crafted image processing reaches **95.5% accuracy**, only 1.1 percentage points behind ResNet-18 (96.6%). Almost all of the gap comes from **missed infections**: ResNet-18 finds 48 more infected cells, while both methods raise a similar number of false alarms.

Companion project: [malaria-cell-classification](https://github.com/solomon4840/malaria-cell-classification) (ResNet-18 transfer learning on the same data and split).

![Detection pipeline](figures/pipeline_steps.png)

## Why this project
Deep learning dominates image classification, but it needs a GPU, pre-trained weights and large amounts of data, and its decisions are hard to explain. In medical screening, especially where computing resources are limited, a transparent method that runs on any computer can be valuable. This project asks: **how close can classical image processing get, and where exactly does deep learning help?**

## Dataset and split
- **Source:** [NIH Malaria Cell Images](https://data.lhncbc.nlm.nih.gov/public/Malaria/) (U.S. National Library of Medicine): 27,558 segmented cell images from Giemsa-stained thin blood smears, 13,779 Parasitized and 13,779 Uninfected.
- **Leakage-free split:** cells are grouped by the 1,408 microscope photos they were cut from, and `GroupShuffleSplit` (seed 42) places each photo in exactly one split: **19,667 train / 3,446 validation / 4,445 test**, with no source photo shared between training and test data.
- The split is identical to the ResNet-18 project, so all three methods are tested on the same cells.

## Method

### 1. Colour spaces
![Colour spaces](figures/colour_spaces.png)

Parasites stand out most clearly in **saturation** and **grayscale**, where they are much darker than the surrounding cell. Hue is dominated by the overall stain colour and is less useful.

### 2. Detection pipeline (OpenCV)
1. **Resize** each cell to 128 × 128.
2. **Cell mask:** pixels brighter than 10 (the background is pure black), **eroded** with a 5 × 5 kernel to drop the dark cell rim.
3. **Darkness map:** each pixel's darkness relative to the cell's **median** brightness, which makes the method robust to lighter or darker slides.
4. **Threshold** the darkness map at level `T`.
5. **Morphological opening** (3 × 3) to remove noise.
6. **Connected components** to separate and measure blobs.

At T = 25 the detector outlines the parasites in the example infected cells and finds no blobs in the uninfected ones (see the figure at the top).

### 3. Hand-crafted features (14 per cell)

| Feature | Meaning |
|---|---|
| `lb_15` … `lb_40` | Largest blob area at darkness thresholds 15–40 |
| `n_blobs`, `blob_fraction` | Number of blobs and fraction of the cell they cover |
| `max_dark`, `p99_dark` | Maximum and 99th-percentile darkness |
| `gray_std` | Brightness variation inside the cell |
| `mean_s`, `mean_v` | Mean HSV saturation and value |
| `blob_s` | Mean saturation of the detected blobs |

![Feature distributions](figures/feature_distributions.png)

`max_dark` and `lb_25` separate the classes well; `gray_std` overlaps heavily.

### 4. Classifiers
- **Rule-based:** "infected if the largest blob is at least `A` pixels at threshold `T`". All 54 combinations were tested on the **training set only**. The best was **A = 20 px at T = 30** (train 95.3%, validation 94.0%), and a broad high-accuracy region shows the rule is robust to the exact values.

![Rule grid](figures/rule_grid.png)

- **Random Forest:** 300 trees on all 14 features (validation 95.2%). The blob-based features matter most; whole-cell averages matter least.

![Feature importance](figures/feature_importance.png)

## Results (test set, 4,445 cells)

| Method | Accuracy | Precision (P) | Recall (P) | ROC AUC | Missed infections | False alarms |
|---|---|---|---|---|---|---|
| Rule-based | 94.9% | 0.967 | 0.937 | – | 150 | 77 |
| Random Forest | **95.5%** | 0.972 | 0.944 | 0.983 | 135 | 65 |
| ResNet-18 (companion project) | 96.6% | 0.973 | 0.964 | 0.993 | 87 | 63 |

![Confusion matrices](figures/confusion_matrices.png)

**Interpretation**
- A single, explainable rule already reaches **94.9%** accuracy; adding all features improves it to **95.5%**.
- The remaining gap to ResNet-18 is **mostly recall**: false alarms are almost identical (65 vs 63), but ResNet-18 misses 48 fewer infected cells. Learned features are better at finding faint and atypical parasites, which is exactly what matters most in screening.
- The classical method needs **no GPU and no pre-trained weights**, processes all 27,558 cells in minutes on a CPU, and every prediction can be traced to a measurable cause (a dark blob of a given size and saturation).

## Error analysis
![Random Forest mistakes](figures/rf_mistakes.png)

The 200 Random Forest errors fall into three groups:
- **Parasites on the cell border**, cut off by the eroded cell mask.
- **Faint, low-contrast parasites** that stay below the darkness threshold.
- **Probable label errors:** cells labelled *Uninfected* that contain a clear purple inclusion.

These are the same kinds of cells that challenged ResNet-18, so part of the remaining error is shared, and some of it comes from the labels rather than from either method.

## Limitations and next steps
- **Border parasites:** use a smaller erosion kernel, or measure darkness near the boundary as a separate feature.
- **Faint parasites:** add saturation-based blob detection.
- **Stain variation:** apply stain normalisation (for example, Reinhard colour transfer) before feature extraction.
- **Texture:** add local binary patterns or Haralick (GLCM) texture features.
- **Hybrid model:** combine the hand-crafted features with ResNet-18 embeddings.
- **Single run:** one split and one random seed.

## Repository structure
```
├── Malaria_Classical_Image_Processing.ipynb   # full pipeline with outputs
├── figures/                                   # plots used in this README
├── requirements.txt
└── README.md
```

## How to run
1. Open `Malaria_Classical_Image_Processing.ipynb` in [Google Colab](https://colab.research.google.com/). A CPU runtime is enough.
2. Run all cells from top to bottom. The notebook downloads the dataset automatically. Feature extraction takes a few minutes.

To run locally: `pip install -r requirements.txt`, then open the notebook in Jupyter.

## Tools
Python, OpenCV, scikit-learn, pandas, NumPy, Matplotlib, Google Colab

## Acknowledgements
Dataset: U.S. National Library of Medicine, NIH Malaria Cell Images.
