
# 🩺 ISIC Skin Lesion Classification: Comparing CNNs, Vision Transformers, and Class-Imbalance Strategies

## Overview

This project investigates deep learning approaches for **nine-class skin lesion classification** using the ISIC skin cancer dataset.

The study compares a convolutional neural network (ResNet-50) with a Vision Transformer (ViT-B/16), while examining how different class-imbalance strategies affect classification performance.

Rather than relying on overall accuracy alone, the experiments evaluate macro F1-score and class-wise precision, recall, and F1-score to examine how models perform across categories with different sample sizes.

## Research Questions

The experiments address three questions:

1. How does ResNet-50 compare with ViT-B/16 on this dataset?
2. Do class-weighted loss, weighted sampling, and focal loss improve performance under class imbalance?
3. How do these approaches affect recognition across individual lesion categories, particularly those with fewer training examples?

## Dataset

The project uses the Kaggle dataset [Skin Cancer ISIC: The International Skin Imaging Collaboration](https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic).

It contains images from nine categories:

- Actinic keratosis
- Basal cell carcinoma
- Dermatofibroma
- Melanoma
- Nevus
- Pigmented benign keratosis
- Seborrheic keratosis
- Squamous cell carcinoma
- Vascular lesion

The original training directory was divided into training and validation subsets using a stratified 85/15 split with `random_state=42`. The original test directory was retained as a separate split.

| Split | Images |
|---|---:|
| Training | 1,903 |
| Validation | 336 |
| Test | 118 |
| **Total** | **2,357** |

The training split contains substantial class imbalance. For example, it includes 372 melanoma images but only 65 seborrheic keratosis images.

**Dataset considerations:** The available dataset does not provide verified patient-level or lesion-level identifiers in the files examined. Consequently, the split should be understood as image-level stratification, not confirmed patient- or lesion-independent partitioning. The original test set was also used in earlier project experiments, so it should not be treated as a completely untouched final evaluation set.

## Experimental Design

Five configurations were implemented and compared.

| Experiment | Architecture | Loss Function | Sampling Strategy |
|---|---|---|---|
| E1 | ResNet-50 | Standard Cross-Entropy | Standard |
| E2 | ResNet-50 | Weighted Cross-Entropy | Standard |
| E3 | ResNet-50 | Standard Cross-Entropy | WeightedRandomSampler |
| E4 | ResNet-50 | Focal Loss | Standard |
| E5 | ViT-B/16 | Standard Cross-Entropy | Standard |

### Model Architectures

**ResNet-50**

An ImageNet-pretrained ResNet-50 was adapted for nine-class classification. Its final classification layer was replaced to match the target categories.

**Vision Transformer (ViT-B/16)**

An ImageNet-pretrained ViT-B/16 was also adapted for nine-class classification, providing a transformer-based comparison with the CNN architecture.

### Class-Imbalance Strategies

Three approaches were investigated:

- **Weighted Cross-Entropy:** Applied class-dependent weights calculated from the training split to modify the contribution of each class to the loss.
- **WeightedRandomSampler:** Increased the sampling probability of examples from underrepresented classes during training.
- **Focal Loss:** Used a focusing parameter to reduce the relative contribution of well-classified examples and emphasize harder predictions.

The strategies were evaluated independently rather than combined into a single configuration.

## Training Configuration

The experiments used the following shared training setup:

- Input resolution: 224 × 224 pixels
- Batch size: 16
- Optimizer: AdamW
- Learning rate: 0.0001
- Weight decay: 0.0001
- Learning-rate scheduler: CosineAnnealingLR
- Maximum training epochs: 15
- Early stopping: Patience of 4 epochs
- Model selection: Validation macro F1-score, with validation loss used as a tie-breaker

Training images underwent resizing, random horizontal flipping, random rotation, and color jitter. Validation and test images used deterministic resizing and normalization.

## Results

The following table summarizes the best validation performance for each experiment.

| Experiment | Best Epoch | Validation Accuracy | Macro F1 |
|---|---:|---:|---:|
| E1: ResNet-50 + Standard CE | 5 | **75.60%** | 0.6735 |
| E2: ResNet-50 + Weighted CE | 9 | 68.75% | 0.6481 |
| E3: ResNet-50 + WeightedRandomSampler | 11 | 70.83% | 0.6645 |
| E4: ResNet-50 + Focal Loss | 2 | 72.32% | 0.6427 |
| E5: ViT-B/16 + Standard CE | 11 | 74.70% | **0.6757** |

### Key Observations

**1. Standard cross-entropy provided the strongest ResNet-50 accuracy.**

The standard ResNet-50 configuration achieved 75.60% validation accuracy and a macro F1-score of 0.6735. Neither weighted cross-entropy nor weighted sampling improved its overall macro F1-score in these experiments.

**2. The ViT-B/16 achieved a marginally higher macro F1-score.**

ViT-B/16 achieved a macro F1-score of 0.6757, compared with 0.6735 for ResNet-50. The difference was small, and the results do not establish a meaningful architectural advantage.

**3. Class-balancing strategies did not guarantee better overall performance.**

Weighted cross-entropy, weighted sampling, and focal loss produced different class-wise outcomes but did not outperform the standard ResNet-50 configuration on validation macro F1.

**4. Aggregate metrics concealed important class-specific weaknesses.**

The standard ResNet-50 achieved 84.85% melanoma recall, but failed to correctly classify any of the 12 seborrheic keratosis validation images. Both the ResNet-50 and ViT-B/16 exhibited this failure.

These findings demonstrate why class-wise evaluation and confusion-matrix analysis are important when assessing models trained on imbalanced medical image datasets.

## Evaluation Approach

Model performance was examined using:

- Overall validation accuracy
- Macro-averaged F1-score
- Class-wise precision, recall, and F1-score
- Confusion matrices
- Inspection of misclassified validation examples

Macro F1 was included to give each class equal weight in the aggregate metric, rather than allowing larger classes to dominate the evaluation.

## Limitations

- **Class imbalance:** Some categories have substantially fewer training examples than others, limiting the available data for learning their visual characteristics.
- **Small validation support:** Seborrheic keratosis has only 12 validation images, making its class-wise metric particularly sensitive to individual predictions.
- **Split methodology:** Patient-level and lesion-level independence could not be verified from the available dataset files.
- **Evaluation scope:** The experiments use one stratified split and one random seed. Repeated runs and independent external evaluation would be needed to establish the stability and generalizability of the results.
- **Clinical applicability:** These experiments are an academic machine-learning investigation, not a clinically validated diagnostic system.

## Repository Structure

```text
skin/
├── data/
│   └── split_manifest.csv
├── src/
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate_validation.py
│   ├── inspect_errors.py
│   ├── inspect_training_class.py
│   ├── audit_dataset.py
│   └── check_training_recall.py
├── prepare_data.py
├── test_data.py
├── test_models.py
├── README.md
└── requirements.txt
```

The dataset images, model checkpoints, and generated training outputs are not included in the repository.

## Tech Stack

- **Language:** Python
- **Deep Learning:** PyTorch, Torchvision
- **Computer Vision:** Pillow
- **Data Processing:** Pandas, NumPy
- **Evaluation:** Scikit-learn
- **Visualization:** Matplotlib

## Future Work

Potential extensions include repeated experiments across multiple random seeds, patient- or lesion-level splitting where identifiers are available, evaluation on an independent dataset, and further investigation of minority-class recognition.

The broader objective is to understand how architecture selection, training strategies, and evaluation methodology influence the reliability of deep learning models for medical image classification.
