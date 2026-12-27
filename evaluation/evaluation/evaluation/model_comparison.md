
# DERM AI: Skin Disease Model Comparison

## Experimental Results

| Metric | DINOv2 | DINOv3 ViT-S/16 | SigLIP 2 |
|---|---:|---:|---:|
| Training accuracy | 93.19% | 93.01% | 94.14% |
| Validation accuracy | Not recorded | 85.62% | 87.61% |
| Test accuracy | 92.11% | 80.13% | 86.65% |
| Balanced accuracy | 88.50% | 80.84% | 86.53% |
| Macro F1-score | 88.77% | 79.44% | 84.73% |
| Weighted F1-score | 92.06% | 80.18% | 86.78% |
| Matthews correlation coefficient | 0.9100 | 0.7769 | 0.8484 |

## Methodology

- DINOv2: Frozen DINOv2 features with a linear classifier.
- DINOv3 ViT-S/16: Frozen image features with class-weighted Logistic Regression.
- SigLIP 2: Frozen image features with class-weighted Logistic Regression.
- Selected SigLIP 2 regularization parameter: C = 0.01.

## Interpretation

DINOv2 has the highest reported test accuracy in these experiments. SigLIP 2 reports higher test accuracy and macro F1-score than DINOv3.

## Limitations

The experiments use different evaluation splits and may differ in dataset composition and image grouping. The results are descriptive rather than a controlled comparison on identical test images. Filename-based grouping may not identify every related or duplicate image. These experimental results do not constitute clinical validation.


