# Machine Learning – MATLAB Example Implementations (MLP & Random Forest)

This repository contains **educational example implementations** of selected machine learning models in MATLAB.

---

## Purpose

The goal of this repository is to:
- Understand **neural networks and ensemble models** at an implementation level
- Practice forward/backward propagation and optimization mechanics
- Analyze the impact of **hyperparameters and regularization**
- Compare custom implementations with MATLAB’s built-in functions

---

## Implemented Topics

## 1. Multilayer Perceptron (MLP) – From Scratch

### Overview
An example implementation of a **single hidden-layer MLP** for multi-class classification using the **Digits dataset**.

### Model Structure
- Input layer (normalized features)
- One hidden layer (10 neurons, ReLU activation)
- Output layer (Softmax)
- Loss function: **Cross-Entropy**

### Key Components
- Forward propagation
- Backpropagation
- Gradient descent parameter updates
- Mini-batch training

### Experiments
- Dataset split: 70% training, 15% validation, 15% test
- Training for 100 epochs
- Training & validation loss curves
- Confusion matrix and classification metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-score

### Comparison
- Re-implemented the same architecture using MATLAB’s `trainnet`
- Compared convergence behavior and final performance

---

## 2. Hyperparameter Tuning & Regularization in MLP

### Baseline Model
- 1 hidden layer (10 neurons)
- Learning rate: 0.01
- No dropout

### Variants
- Lower learning rate (0.001)
- Increased hidden layer size (20 neurons)
- Dropout regularization (p = 0.2)

### Analysis
- Training vs. validation loss comparison
- Impact of:
  - Learning rate
  - Model capacity
  - Dropout on generalization
- Identification of overfitting / underfitting patterns
- Suggested improvements based on observations

### MATLAB Comparison
- Reproduced experiments using `feedforwardnet`
- Compared results with custom dropout-based implementation

---

## 3. Random Forest – Classification Example

### Dataset
UCI Heart Disease dataset (binary classification)

### Preprocessing
- Handling missing values
- Binary label transformation
- Feature normalization
- Train / validation / test split

### Baseline Model
- 100 trees
- Feature randomness: √d
- Majority voting

### Hyperparameter Variants
- Reduced number of trees
- Increased feature subset size
- Minimum leaf size constraint

### Evaluation
- Training & validation accuracy curves
- Test accuracy comparison
- Overfitting / underfitting analysis

### Feature Importance
- Extracted feature importance using TreeBagger
- Visualized importance scores
- Interpreted dominant predictors for heart disease

---
