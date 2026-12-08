# Chapter 1: Introduction

## 1.1 Background
Counterfeit banknotes pose a significant challenge to financial institutions, businesses, and the general public. Traditional banknote verification methods often require specialized equipment or manual inspection, which can be time-consuming and prone to human error. With the advancement of machine learning, automated classification systems can provide a faster and more reliable solution for banknote authentication based on statistical features extracted from images.

## 1.2 Problem Statement (问题陈述)
The primary problem is to accurately distinguish between authentic and inauthentic banknotes based on their numerical characteristics. Manual verification is inefficient, and traditional machines may not always catch sophisticated counterfeits. This project aims to develop a machine learning-based Banknote Authentication System using a Multi-Layer Perceptron (MLP) neural network. The system will analyze four statistical features extracted from banknote images (variance, skewness, curtosis, and entropy) to classify banknotes as genuine or forged.

## 1.3 Project Objectives (项目目标)
By the end of this project, we aim to achieve the following objectives:
1. To explore and analyze the Banknote Authentication Dataset.
2. To preprocess the dataset and prepare suitable input features for MLP training.
3. To develop and compare at least two different MLP configurations for banknote classification.
4. To evaluate model performance using appropriate classification metrics (Accuracy, Precision, Recall, F1-score, and Confusion Matrix).
5. To develop a user-friendly application that predicts whether a banknote is authentic or inauthentic based on user input.

## 1.4 Project Scope (项目范围)
**In Scope (包含的内容):**
- Binary classification of banknotes using the UCI Banknote Authentication Dataset.
- Using four numerical input features: variance, skewness, curtosis, and entropy.
- Implementing a Multi-Layer Perceptron (MLP) neural network.
- Developing an interactive web application (Streamlit) for user predictions.

**Out of Scope (不包含的内容):**
- The system does NOT perform direct image recognition, camera-based scanning, or real-time physical banknote verification. It strictly relies on the numerical features extracted from the images.

## 1.5 Research Questions (研究问题)
1. How effectively can an MLP classify authentic and inauthentic banknotes?
2. How do different MLP architectures (e.g., number of hidden layers and neurons) affect classification performance?
3. Which evaluation metrics are most suitable for assessing the classification model?

## 1.6 Project Significance (项目意义)
This project provides a practical application of neural networks in the financial security domain. By automating the authentication process, it helps reduce the risk of accepting counterfeit currency and demonstrates the effectiveness of MLPs in solving real-world binary classification problems.