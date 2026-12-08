# Data Specification for Banknote Authentication

## 1. Dataset Information
- **Dataset Name**: Banknote Authentication Dataset
- **Source**: UCI Machine Learning Repository
- **Total Instances**: 1,372
- **Input Features**: 4
- **Output Classes**: 2 (Binary Classification)

## 2. Input Features
The model requires exactly 4 numerical input features. The features must be provided in the following exact order:
1. **variance** (Float) - Variance of Wavelet Transformed Image
2. **skewness** (Float) - Skewness of Wavelet Transformed Image
3. **curtosis** (Float) - Curtosis of Wavelet Transformed Image
4. **entropy** (Float) - Entropy of Image

*(Note: Keep the original spelling "curtosis" as it is used in the dataset and code, do not change to "kurtosis")*

## 3. Target Variable
- **0** = Genuine Banknote (真币)
- **1** = Forged Banknote (假币)

## 4. Input Requirements
- Exactly four numerical values must be provided.
- All values must be finite numbers (no missing values, no NaN, no Infinity).
- Inputs must follow the specified feature order.

## 5. Preprocessing Requirements (CRITICAL)
- **StandardScaler**: The model was trained on standardized features. 
- You **MUST** load the saved `standard_scaler.joblib` file (located in `data/processed/`) to transform any new user input before passing it to the MLP model.
- **DO NOT** fit a new scaler during prediction. Use the exact same scaler saved during preprocessing.
- Apply the same feature order (variance, skewness, curtosis, entropy) used during model training.

## 6. Prediction Output
The system returns:
- Predicted Class (0 or 1)
- Predicted Class Label (Genuine or Forged)
- Prediction Probability (Confidence score for each class)