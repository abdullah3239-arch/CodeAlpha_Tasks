# Breast Cancer Classification using Machine Learning

A comprehensive machine learning project for classifying breast tumors as **malignant (cancerous)** or **benign (non-cancerous)** using the Wisconsin Breast Cancer Dataset, achieving **97.37% accuracy** with only **1 false negative**.

## 📋 Problem Statement

Breast cancer is one of the most common cancers among women worldwide. Early detection and accurate classification of breast tumors can significantly improve treatment outcomes and survival rates. This project aims to build a reliable classification model to assist in early diagnosis while minimizing false negatives (the most critical error in cancer detection).

## 🎯 Project Objectives

- Perform comprehensive Exploratory Data Analysis (EDA)
- Train and compare multiple classification models
- Optimize model performance through feature selection and hyperparameter tuning
- **Minimize false negatives** (missing malignant cases is life-threatening)
- Achieve the best possible accuracy through ensemble methods
- Create an interpretable and reliable classification system

## 📊 Dataset

**Source**: Breast Cancer Wisconsin Dataset (`data.csv`)

**Statistics**:
- **Samples**: 569 patients
- **Features**: 30 numeric features (computed from digitized images)
- **Target Classes**: 
  - Benign (B): 357 cases
  - Malignant (M): 212 cases
- **Class Imbalance**: Yes (handled using SMOTE)

**Feature Categories**:
- `_mean`: Mean values of characteristics
- `_se`: Standard error of characteristics  
- `_worst`: Worst/largest values of characteristics

**Top 9 Selected Features** (based on Random Forest importance):
1. area_worst
2. concave points_worst
3. concave points_mean
4. radius_worst
5. concavity_mean
6. perimeter_worst
7. perimeter_mean
8. radius_mean
9. area_mean

## 🛠️ Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
joblib
```

Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost joblib
```

## 🔍 Methodology

### 1. Data Preprocessing

- **Missing Values**: Dropped `Unnamed: 32` column (all nulls) and `id` column (identifier)
- **Outliers**: Detected using IQR method but retained (represent genuine rare medical cases)
- **Scaling**: Applied RobustScaler (prepared but not used for tree-based models)
- **Encoding**: LabelEncoder for target (B→0, M→1)
- **Class Imbalance**: Addressed using **SMOTE** (Synthetic Minority Over-sampling Technique)
  - Before SMOTE: 285 Benign, 170 Malignant (training set)
  - After SMOTE: Balanced training data

### 2. Model Training & Comparison

Four classification models were initially trained and evaluated:

| Model | Initial Test Accuracy |
|-------|----------------------|
| Random Forest | ~96.49% |
| XGBoost | ~95% |
| Logistic Regression | ~94% |
| SVM | ~93% |

**Winner**: Random Forest Classifier (selected for optimization)

### 3. Feature Selection & Engineering

- Leveraged Random Forest's `feature_importances_` 
- Selected **top 9 most important features** from 30 original features
- Applied SMOTE to the reduced feature set
- Reduced model complexity while improving accuracy
- Eliminated redundant features

### 4. Hyperparameter Tuning

**GridSearchCV** was applied to fine-tune the Random Forest model:

**Search Space**:
```python
param_grid = {
    'n_estimators': [150, 200, 250],
    'max_depth': [10, 12, 14],
    'min_samples_split': [8, 10, 12],
    'min_samples_leaf': [4, 5, 6],
    'max_features': ['sqrt', 'log2']
}
```

**Best Parameters Found**:
```python
{
    'max_depth': 10,
    'max_features': 'sqrt',
    'min_samples_leaf': 4,
    'min_samples_split': 8,
    'n_estimators': 150
}
```

### 5. Ensemble Learning

To further improve performance, a **Voting Classifier** ensemble was created:

- **Random Forest** (weight: 2) - Best performer
- **XGBoost** (weight: 1)
- **SVM** (weight: 1)
- **Voting**: Soft voting with probability-based predictions

## 📈 Results

### Final Model Performance (Tuned Random Forest)

- **Test Accuracy**: **97.37%** ✨
- **AUC Score**: **0.9954** (near-perfect discrimination)
- **Confusion Matrix**:
  - True Negatives: 69 (correctly identified benign cases)
  - False Positives: 2 (benign classified as malignant)
  - **False Negatives: 1** ⚠️ (malignant classified as benign - critical metric)
  - True Positives: 42 (correctly identified malignant cases)

### Classification Report

```
              precision    recall  f1-score   support

      Benign       0.99      0.97      0.98        71
   Malignant       0.95      0.98      0.97        43

    accuracy                           0.97       114
   macro avg       0.97      0.98      0.97       114
weighted avg       0.97      0.97      0.97       114
```

### Key Achievements

✅ **Outstanding accuracy**: 97.37% on test set  
✅ **Exceptional AUC**: 0.9954 (near-perfect)  
✅ **Minimal false negatives**: Only 1 (critical for cancer detection)  
✅ **High recall for malignant**: 98% (only missed 1 out of 43 cases)  
✅ **Feature reduction**: 30 → 9 features with improved performance  
✅ **Robust validation**: 5-fold cross-validation during tuning  
✅ **Ensemble confirmation**: Voting classifier achieved identical performance

## 🚀 Usage

### Training the Model

```python
python cancerupdated.py
```

The script will:
1. Load and preprocess the dataset
2. Perform comprehensive EDA with visualizations
3. Handle class imbalance using SMOTE
4. Train and compare 4 different models
5. Select and extract top 9 features based on importance
6. Apply SMOTE to the reduced feature set
7. Train optimized Random Forest with initial hyperparameters
8. Perform GridSearchCV for hyperparameter tuning
9. Train and evaluate Voting Classifier ensemble
10. Generate evaluation metrics and visualizations
11. Save the final model as `cancer_classification.pkl`

### Loading the Saved Model

```python
import joblib
import pandas as pd

# Load the trained model
model = joblib.load('cancer_classification.pkl')

# Prepare input data (must contain the 9 selected features in correct order)
input_data = pd.DataFrame({
    'area_worst': [value],
    'concave points_worst': [value],
    'concave points_mean': [value],
    'radius_worst': [value],
    'concavity_mean': [value],
    'perimeter_worst': [value],
    'perimeter_mean': [value],
    'radius_mean': [value],
    'area_mean': [value]
})

# Make prediction
prediction = model.predict(input_data)
probability = model.predict_proba(input_data)

# Interpret results
# 0 = Benign, 1 = Malignant
print(f"Prediction: {'Malignant' if prediction[0] == 1 else 'Benign'}")
print(f"Confidence: {max(probability[0]) * 100:.2f}%")
```

## 📁 Project Structure

```
.
├── cancerupdated.py              # Main script
├── data.csv                      # Dataset
├── cancer_classification.pkl     # Saved model (generated after training)
└── README.md                     # This file
```

## 📊 Visualizations

The project generates comprehensive visualizations:

1. **Boxplots**: Feature distribution and outlier detection across all 30 features
2. **Correlation Heatmap**: 20x15 heatmap showing feature relationships
3. **Class Distribution**: Before and after SMOTE application
4. **Confusion Matrices**: For each model during initial comparison
5. **ROC Curve**: With AUC score (0.9954)
6. **Final Confusion Matrix**: Heatmap for optimized model showing only 1 FN

## 🔑 Key Techniques Used

### Data Balancing
- **SMOTE** (Synthetic Minority Over-sampling Technique)
- Applied after feature selection for optimal results
- Balanced training data prevents model bias

### Feature Engineering
- **Feature Importance Analysis**: Random Forest-based ranking
- **Dimensionality Reduction**: 30 → 9 features (70% reduction)
- Improved interpretability without sacrificing performance

### Model Optimization
- **GridSearchCV**: 5-fold cross-validation
- **Stratified Sampling**: Maintains class distribution
- **Hyperparameter Space**: 360 combinations tested

### Ensemble Methods
- **Voting Classifier**: Soft voting with weighted predictions
- **Model Diversity**: Tree-based, linear, and kernel methods
- **Weight Optimization**: RF=2, XGB=1, SVM=1

## 🎓 Lessons Learned

1. **Feature selection** can dramatically improve model performance and interpretability
2. **SMOTE application** after feature selection yields better results than before
3. **Tree-based models** are naturally robust to outliers (no scaling needed)
4. **Domain knowledge** is crucial: false negatives > false positives in cancer detection
5. **Hyperparameter tuning** can reduce errors from 2 to 1 false negative
6. **Ensemble methods** validate single model performance when results match
7. **Simpler models** (9 features) often outperform complex ones (30 features)

## 📊 Model Comparison Summary

| Approach | Accuracy | False Negatives | AUC Score |
|----------|----------|----------------|-----------|
| Initial RF (all features) | 96.49% | 2 | ~0.99 |
| Feature-selected RF | 96.49% | 2 | ~0.99 |
| **Tuned RF (9 features)** | **97.37%** | **1** ✅ | **0.9954** |
| Ensemble Voting | 97.37% | 1 | 0.9954 |

## 🔮 Future Improvements

- Implement **k-fold cross-validation** on final model for more robust evaluation
- Explore **deep learning** approaches (Neural Networks, CNNs on imaging data)
- Add **SHAP values** for model explainability and clinical interpretability
- Try **Optuna** or **Bayesian Optimization** for advanced hyperparameter tuning
- Develop **web application** using Flask/Streamlit for clinical deployment
- Integrate with **medical imaging data** for multi-modal predictions
- Implement **cost-sensitive learning** to further penalize false negatives
- Create **confidence intervals** for predictions

## 📝 Citation

**Dataset**: Breast Cancer Wisconsin (Diagnostic) Data Set  
**Source**: UCI Machine Learning Repository / sklearn.datasets  
**Creators**: Dr. William H. Wolberg, W. Nick Street, Olvi L. Mangasarian

## ⚠️ Medical Disclaimer

**IMPORTANT**: This model is for **educational and research purposes only**. It should **NEVER** be used as a substitute for professional medical diagnosis or clinical decision-making. 

- Always consult qualified healthcare professionals for medical decisions
- This tool does not replace mammography, biopsy, or expert pathology
- The model has a 1/43 false negative rate - lives depend on proper medical care
- Regulatory approval required before any clinical use

## 📊 Performance Metrics Explained

- **Accuracy**: Overall correctness (97.37%)
- **Precision (Malignant)**: When model says malignant, it's right 95% of the time
- **Recall (Malignant)**: Model catches 98% of actual malignant cases (only missed 1)
- **AUC-ROC**: 0.9954 = excellent discrimination between classes
- **False Negative**: 1 case - the most critical error in cancer detection

## 📄 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Areas of interest:
- Additional feature engineering techniques
- Alternative ensemble methods
- Explainability enhancements
- Deployment solutions

## 👨‍💻 Author

Machine Learning Project - Breast Cancer Classification

---

**Remember**: Early detection saves lives. This model aims to support, not replace, medical professionals in their critical work.