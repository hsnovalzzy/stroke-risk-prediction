# Stroke Risk Prediction

## Project Overview

This project focuses on predicting stroke occurrence using machine learning techniques based on demographic, medical, and lifestyle-related features.

The primary objective is to develop a binary classification model while addressing challenges such as missing values, class imbalance, and classification threshold selection.

## Dataset Overview

The healthcare dataset consists of 5,110 observations and 12 columns.

Key features include:

- Age
- Gender
- Hypertension
- Heart disease
- Average glucose level
- Body Mass Index (BMI)
- Smoking status
- Marital status
- Work type
- Residence type

The target variable is `stroke`:

- 0: No stroke
- 1: Stroke

### Class Distribution

| Class | Observations | Percentage |
|---|---:|---:|
| No Stroke | 4,861 | 95.13% |
| Stroke | 249 | 4.87% |

The dataset is highly imbalanced, making accuracy alone an insufficient evaluation metric.

## Technologies and Libraries

- Python
- Pandas
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Google Colab
- Jupyter Notebook

## Data Cleaning and Preprocessing

- Dataset inspection and descriptive statistical analysis
- Identification of 201 missing BMI values
- Removal of the unnecessary ID column
- Separation of numerical and categorical features
- Median imputation for numerical features
- Most frequent imputation for categorical features
- One-Hot Encoding for categorical variables
- StandardScaler for numerical feature scaling

## Machine Learning Pipeline

A structured machine learning pipeline was implemented to integrate data preprocessing, class imbalance handling, and model training.

The pipeline consists of:

1. Numerical and categorical preprocessing
2. Feature transformation using ColumnTransformer
3. Class imbalance handling using SMOTE
4. Model training using XGBoost Classifier
5. Probability-based prediction
6. Decision threshold analysis
7. Model performance evaluation

Preprocessing and oversampling are fitted using training data to reduce the risk of data leakage.

## Class Imbalance Handling

Synthetic Minority Over-sampling Technique (SMOTE) was applied to address the imbalance between stroke and non-stroke observations.

Configuration:

- Sampling strategy: 0.5
- Random state: 42

## Model Development

The XGBoost Classifier was selected for binary classification.

Model configuration:

- Algorithm: XGBClassifier
- Maximum tree depth: 3
- Training set: 80%
- Test set: 20%
- Random state: 42
- Stratified train-test split

## Model Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 95.65% |
| Testing Accuracy | 94.62% |

Although the model achieves high accuracy, additional evaluation metrics are necessary because of the imbalanced nature of the dataset.

## Decision Threshold Analysis

Different classification thresholds ranging from 0.05 to 0.90 were evaluated to investigate the trade-off between precision, recall, accuracy, and F1-score.

| Threshold | Accuracy | Recall | Precision | F1-Score |
|---|---:|---:|---:|---:|
| 0.05 | 64.97% | 82.00% | 10.51% | 18.64% |
| 0.10 | 73.78% | 74.00% | 12.67% | 21.64% |
| 0.20 | 82.78% | 44.00% | 12.94% | 20.00% |
| 0.30 | 89.53% | 32.00% | 17.98% | 23.02% |
| 0.40 | 93.25% | 24.00% | 27.91% | 25.81% |
| 0.50 | 94.62% | 12.00% | 35.29% | 17.91% |

Lower classification thresholds improve the detection of positive stroke cases but increase the number of false positives.

Among the evaluated thresholds, 0.40 achieved the highest observed F1-score, while 0.05 achieved the highest recall.

## Key Findings

- Accuracy alone can be misleading when evaluating imbalanced datasets.
- SMOTE addresses class imbalance during model training.
- Classification thresholds significantly influence model performance.
- Increasing recall comes at the cost of reduced precision.
- The appropriate threshold depends on the objectives and requirements of the classification task.

## Project Structure

- `stroke_prediction.ipynb` - Machine learning implementation
- `healthcare-dataset-stroke-data.csv` - Healthcare dataset
- `README.md` - Project documentation

## Installation

Install the required Python libraries:

```bash
pip install pandas scikit-learn imbalanced-learn xgboost
```

## How to Run

1. Clone or download the repository.
2. Install the required libraries.
3. Open the notebook in Jupyter Notebook or Google Colab.
4. Ensure that the dataset is accessible.
5. Update the dataset path if necessary.
6. Run all notebook cells.

## Future Improvements

- Hyperparameter optimization
- Cross-validation
- ROC-AUC and Precision-Recall AUC analysis
- Comparison with alternative classification algorithms
- Feature importance and SHAP analysis
- Threshold selection using a separate validation set
- External model validation

## Conclusion

This project demonstrates the practical application of machine learning pipelines, data preprocessing, imbalanced classification, and decision threshold analysis in a healthcare-related classification problem.

The results highlight the importance of selecting appropriate evaluation metrics rather than relying solely on classification accuracy.

## Disclaimer

This project was developed for educational and research purposes. The model is not clinically validated and should not be used for medical diagnosis or clinical decision-making.
