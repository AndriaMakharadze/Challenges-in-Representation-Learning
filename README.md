# Facial Expression Recognition - FER2013

## Overview
Kaggle Competition: [Challenges in Representation Learning: Facial Expression Recognition](https://www.kaggle.com/competitions/challenges-in-representation-learning-facial-expression-recognition-challenge)

7 emotion classes: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral  
Dataset: 28,709 training / 3,589 validation / 3,589 test images (48x48 grayscale)

WandB Project: https://wandb.ai/amakh23-free-university-of-tbilisi-/FER2013-AM

## Results Summary

| Model | Train Acc | Val Acc | Gap | Verdict |
|-------|-----------|---------|-----|---------|
| TinyCNN | 64.7% | 56.7% | 8% | Underfitting |
| MediumCNN | 60.4% | 62.0% | -1.6% | Best fit |
| MediumCNN_NoReg | 77.1% | 62.4% | 14.7% | Overfitting |
| ResNet18 | 94.1% | 64.1% | 30% | Heavy overfitting |
| ResNet18_frozen | 68.0% | 53.9% | 14% | Too constrained |

## Architectures

### Architecture 1: TinyCNN (Underfitting baseline)
- 2 conv layers, 16 to 32 filters
- Single FC layer (128 units)
- Result: 56.7% val accuracy
- Analysis: Model is too small to capture facial expression complexity. Intentionally used as baseline to show underfitting.

### Architecture 2: MediumCNN (Best performing custom CNN)
- 5 conv layers, 32 to 64 to 128 filters
- BatchNorm after every conv layer
- Dropout2d(0.25) after each block, Dropout(0.5) in classifier
- Result: 62.0% val accuracy
- Analysis: BatchNorm stabilizes training, Dropout prevents overfitting. Train acc approximately equals val acc - well balanced.

### Architecture 3: MediumCNN without Regularization (Overfitting demonstration)
- Same architecture as MediumCNN but no BatchNorm, no Dropout
- Result: Train 77.1% vs Val 62.4% - 14.7% gap
- Analysis: Without regularization the model memorizes training data. Val loss increases after epoch 25 while train loss keeps dropping - textbook overfitting.

### Architecture 4: ResNet18 Pretrained (Transfer learning)
- ImageNet pretrained ResNet18, FC replaced with Dropout(0.5) + Linear(7)
- LR: 0.0001, weight decay: 1e-4
- Result: Train 94.1% vs Val 64.1% - 30% gap
- Analysis: Severe overfitting. Best checkpoint was around epoch 9 at 63.8% before memorization began.

### Architecture 5: ResNet18 Frozen Early Layers (Hyperparameter experiment)
- Layers before layer4 frozen, stronger dropout, LR: 0.00005
- Result: 53.9% val accuracy
- Analysis: Freezing too many layers removed useful capacity. ImageNet features do not transfer perfectly to 48x48 grayscale faces.

## Key Findings
1. Regularization matters: Arch 2 vs Arch 3 shows BN+Dropout closes train/val gap from 14.7% to near zero
2. Capacity vs dataset size: ResNet18 has too much capacity for FER2013 without strong regularization
3. Transfer learning tradeoffs: Pretrained features help early convergence but require careful regularization
4. Frozen layers backfired: Freezing early layers hurt because model could not adapt to grayscale 48x48 input

## Training Strategy
- Optimizer: Adam (lr=0.001 for CNNs, lr=0.0001 for ResNet)
- Scheduler: ReduceLROnPlateau (patience=3, factor=0.5)
- Augmentation: RandomHorizontalFlip, RandomRotation(10), ColorJitter
- Batch size: 64

## Repository Structure
fer_experiments.ipynb - Main training notebook
README.md

## WandB Tracking
All experiments logged at: https://wandb.ai/amakh23-free-university-of-tbilisi-/FER2013-AM
Metrics logged per epoch: train/loss, train/accuracy, val/loss, val/accuracy, lr
