# CIFAR-10 Image Classification with Neural Networks

This project uses Python, PyTorch, scikit-learn, pandas, NumPy, Matplotlib and Seaborn to develop and evaluate feed-forward neural networks that classify CIFAR-10 images into 10 object categories. Its purpose is to determine how network architecture, optimizer choice and regularization affect a model's ability to generalize to unseen images. The enhanced model achieved **56.5% test accuracy** and a **ROC-AUC of 0.910**, compared with 49.0% and 0.864 for the baseline. It also reduced the gap between training and test accuracy from 26.1 to 15.9 percentage points, which indicates less overfitting. The results show the value of combining greater model capacity with dropout, weight decay and early stopping, and they point to convolutional networks as the natural next step.

![Sample CIFAR-10 images, two per class](images/sample_images.png)

## Contents

- [Dataset](#dataset)
- [Repository structure](#repository-structure)
- [Workflow](#workflow)
- [Models](#models)
- [Results](#results)
- [How to run](#how-to-run)
- [Limitations and next steps](#limitations-and-next-steps)
- [Credits](#credits)

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) contains 60,000 colour images, 6,000 for each class: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck. The notebook loads it from [Hugging Face](https://huggingface.co/datasets/uoft-cs/cifar10), so there is nothing to download by hand.

| Split | Images | Use |
|---|---:|---|
| Training | 45,000 | Fitting the models |
| Validation | 5,000 | Choosing settings and early stopping |
| Test | 10,000 | Final evaluation only |

The validation set is a stratified 10% of the original training set, so every split has the same number of images per class.

## Repository structure

```text
.
├── CIFAR10_Project2.ipynb    # Full project: data, models, experiments, evaluation
├── README.md                 # Project overview
├── requirements.txt          # Python packages
├── .gitignore                # Excludes checkpoints and temporary files
└── images/                   # Figures used in this README
```

Running the notebook also creates two model checkpoints, which are not stored in the repository:

| File | Contents |
|---|---|
| `best_model_q13.pt` | Best weights of the early-stopping model |
| `best_model_B.pt` | Best weights of Model B, the final model |

## Workflow

| Phase | What it covers |
|---|---|
| **1. Data preparation** | Decoding images, custom `Dataset` and `DataLoader`, stratified split, scaling to 0–1 and standardization, class balance check |
| **2. Network design** | A single neuron calculated by hand, building the MLP, then comparing activations, depth, width, dropout, L2 weight decay, optimizers, learning rates and batch sizes |
| **3. Training and evaluation** | One training step explained, learning curves, early stopping, checkpointing, test metrics, and baseline against enhanced model |

The scaler is fitted on the training set only, which prevents data leakage.

## Models

Every network takes a flattened image of 3,072 values (32 × 32 × 3) and outputs 10 class scores. All of them are trained with cross-entropy loss.

| Model | Hidden layers | Activation | Regularization | Optimizer | Parameters |
|---|---|---|---|---|---:|
| **Model A** (baseline) | 128, 64 | ReLU | None | SGD + momentum, lr 0.01 | 402,250 |
| **Early-stopping model** | 256, 128 | ReLU | Dropout 0.2, early stopping | Adam, lr 0.001 | 820,874 |
| **Model B** (enhanced) | 1024, 512, 256 | LeakyReLU | Dropout 0.3, L2 1e-4, early stopping | Adam, lr 0.001, reduced on plateau | 3,805,450 |

Two classes define the networks in the notebook:

- **`MLP`** is a fixed 512, 256, 128 network with 1,738,890 parameters. It introduces the architecture and is shown below.
- **`FlexMLP`** accepts any depth, width, activation and dropout rate. All experiments and the three models above use it.

![Architecture of the fixed MLP: 3072, 512, 256, 128, 10](images/mlp_architecture.png)

## Results

These results come from a full run in Google Colab.

### Final comparison on the test set

| Metric | Model A (baseline) | Model B (enhanced) |
|---|---:|---:|
| Accuracy | 0.490 | **0.565** |
| Precision (macro) | 0.500 | **0.567** |
| Recall (macro) | 0.490 | **0.565** |
| F1 (macro) | 0.492 | **0.564** |
| ROC-AUC (one-vs-rest, macro) | 0.864 | **0.910** |
| Gap between train and test accuracy | 0.261 | **0.159** |
| Training time | **50 s** | 134 s |

Model B wins on every quality metric and overfits less, even though it has more than nine times as many parameters. The early-stopping model falls in between, with 52.8% test accuracy.

![Loss, accuracy and test metrics for Model A and Model B](images/model_a_vs_b.png)

### What the experiments showed

The comparison experiments used a stratified subset of 10,000 training images and 15 epochs. Their accuracies are therefore lower than the final results and are only comparable with each other.

| Experiment | Best setting | Best validation accuracy | Finding |
|---|---|---:|---|
| Activation | LeakyReLU | 0.452 | ReLU was close at 0.443. A network with no activation was worst at 0.375. |
| Depth | 2 hidden layers | 0.455 | A third layer did not help (0.445). |
| Width | 128 neurons | 0.455 | Wider networks scored higher but overfitted more. |
| Dropout | 0.0 and 0.2 almost tied | 0.456 / 0.455 | Dropout 0.2 halved the final gap between training and validation accuracy, from 0.435 to 0.214. |
| L2 weight decay | None | 0.456 | A value of 0.01 reduced overfitting but lowered accuracy to 0.430. |
| Optimizer and learning rate | RMSprop, lr 0.0001 | 0.461 | Adam and RMSprop both failed to train well at lr 0.01. |
| Batch size | 32 | 0.448 | All sizes were within 0.005, and 256 trained more than three times faster than 32. |

![Best validation accuracy by activation, depth and width](images/architecture_comparison.png)

### Overfitting

Without regularization, validation loss reached its minimum at epoch 6 and then rose, while training accuracy climbed to 85%. This is why Model B uses dropout, weight decay and early stopping.

![Learning curves over 30 epochs without regularization](images/learning_curves_30_epochs.png)

### Where the models make mistakes

Cats and birds are the hardest classes for both final models. The confusion matrix below is for the early-stopping model. Its most common mix-ups are cat with dog, and automobile with truck.

![Confusion matrix and ROC curves for the early-stopping model](images/confusion_matrix_roc.png)

### Example predictions from Model B

![Model B predictions on 12 test images](images/inference_examples.png)

## How to run

### Google Colab (recommended)

1. Open [Google Colab](https://colab.research.google.com) and upload `CIFAR10_Project2.ipynb`.
2. Select **Runtime → Change runtime type** and choose a GPU.
3. Select **Runtime → Run all**.

### On your computer

From the project folder:

```bash
pip install -r requirements.txt
jupyter notebook CIFAR10_Project2.ipynb
```

The notebook uses a GPU when one is available and otherwise runs on the CPU, which is much slower. The random seed is fixed at 42, but results can still vary slightly between machines.

## Limitations and next steps

- **MLPs ignore image structure.** Flattening an image discards the position of its pixels. A convolutional neural network (CNN) is the natural next step.
- **Settings were chosen on a subset.** The best values could differ on the full training set, and each setting was run only once.
- **The data may carry bias.** CIFAR-10 is a subset of Tiny Images, which was withdrawn because it contained offensive content. Per-class checks are important before any practical use.

Other improvements to try are data augmentation, batch normalization and transfer learning.

## Credits

Created by Aleksandra as part of a two-person group project for the BDA500 deep learning course.

Dataset: Alex Krizhevsky, [*Learning Multiple Layers of Features from Tiny Images*](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf), 2009.
