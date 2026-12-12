# DSCI 552 Image Classification

Transfer learning for seven-class scene classification using the Intel scene image dataset.

## Contents

- `Verma_Karan_Project.ipynb` — executed notebook with preprocessing, augmentation, frozen pretrained feature extractors, training curves, and train/validation/test metrics.
- `requirements.txt` — Python dependencies.

The dataset is intentionally not included in this repository. Keep the professor-provided directory structure and set `DATA_DIR` near the beginning of the notebook to the local dataset location. The expected structure is:

```text
data/
├── seg_train/<class folders>/
└── seg_test/<class folders>/
```

The notebook compares ResNet50, ResNet101 (the instructor-confirmed replacement for the assignment's ResNet100 label), EfficientNetB0, and VGG16. The convolutional backbones are frozen and only the replacement classification head is trained.

## Running

```bash
python -m pip install -r requirements.txt
jupyter notebook Verma_Karan_Project.ipynb
```

The notebook uses a visible GPU when available and falls back to CPU. On Apple Silicon, `tensorflow-metal` is installed conditionally by `requirements.txt`.

## Course context

USC DSCI 552 coursework. The notebook is an academic submission and includes an executed run for reproducibility.
