# Flower Classification with Convolutional Neural Networks

A CNN built with TensorFlow/Keras to classify images of 5 flower species
(daisy, dandelion, roses, sunflowers, tulips) from the
[TensorFlow flower_photos dataset](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz).

## Author
Aida Esmaeilzadeh

## Overview

The notebook walks through the full workflow of designing, tuning, and
evaluating a CNN image classifier:

1. **Preprocessing** — loading the dataset, an 80/20 train/validation split,
   pixel normalization to `[0, 1]`, and an optimized `tf.data` pipeline
   (`cache` + `prefetch`).
2. **Hyperparameter search** — a Bayesian search with **Optuna** over the
   number of convolutional layers, filter counts, dense layer size, dropout
   rate, optimizer, and learning rate.
3. **Baseline model & overfitting diagnosis** — training the
   Optuna-selected architecture and identifying a large train/validation
   accuracy gap.
4. **Regularized model** — adding data augmentation (flip/rotation/zoom),
   batch normalization, L2 weight regularization, and distributed dropout to
   close the overfitting gap.
5. **Evaluation** — accuracy, precision, and recall on both training and
   validation sets, with a full per-class classification report.
6. **Optimizer comparison** — Adam vs. RMSprop vs. SGD, and a small grid
   search over 3 optimizers x 3 learning rates.
7. **Inference** — running the trained model on two brand-new images not
   in the dataset.

## Key results

| Metric | Value |
|---|:---:|
| Best validation accuracy (RMSprop) | **74.11%** |
| Training accuracy (final regularized model) | 81.47% |
| Best optimizer | Adam (learning rate 0.0006) for fast convergence; RMSprop for best final accuracy over a longer run |
| Strongest class | sunflowers (F1 = 0.8525) |
| Most challenging class | roses (precision = 0.5569) |

The initial (unregularized) model reached >99% training accuracy but
plateaued at ~70% validation accuracy — a clear sign of overfitting. Adding
data augmentation, batch normalization, L2 regularization, and distributed
dropout closed that gap to under 3 percentage points while also improving
validation accuracy to over 73%.

## Repository contents

```
.
├── README.md
└── flower_cnn_classification.ipynb   # Full notebook: preprocessing, hyperparameter search,
                                        # training, evaluation, and inference
```

## Running the notebook

The notebook was developed for Google Colab (GPU runtime recommended) but
runs in any standard Jupyter environment with TensorFlow installed.

```bash
pip install tensorflow optuna optuna-integration scikit-learn pandas matplotlib
jupyter notebook flower_cnn_classification.ipynb
```

The flower dataset is downloaded automatically via
`tf.keras.utils.get_file` on first run.
