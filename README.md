# Credit Card Fraud Detection Using Machine Learning

## 1. Project Overview

This project focuses on detecting fraudulent credit card transactions using supervised machine learning techniques.

The dataset contains highly imbalanced transaction records, where legitimate transactions significantly outnumber fraudulent ones.

The objective was to build and compare two machine learning models:

- Logistic Regression
- Random Forest Classifier

SMOTE (Synthetic Minority Over-sampling Technique) was used to address class imbalance during model training.

## 2. Project Objectives

- Explore and prepare the credit card transaction dataset.
- Address class imbalance using SMOTE.
- Build machine learning pipelines.
- Apply cross-validation and hyperparameter tuning.
- Evaluate model performance using Precision, Recall, F1-Score and ROC-AUC.
- Compare both models and identify the stronger performer.

## 3. Dataset

The project uses the `creditcard.csv` dataset.

Dataset details:

- Total transactions: 284,807
- Total features: 30
- Fraudulent transactions: 492
- Legitimate transactions: 284,315
- Target variable: `Class`

The target variable is:
- `0` = Legitimate transaction
- `1` = Fraudulent transaction

## 4. Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Imbalanced-learn
- Jupyter Notebook
- Visual Studio Code

## 5. Methodology

### Data Preparation
The dataset was loaded and explored before separating the features from the target variable.

### Train-Test Split
The data was divided into:
- 80% training data
- 20% testing data

Stratified sampling was used to maintain the class distribution in both datasets.

### Handling Class Imbalance
SMOTE was applied within the machine learning pipelines to generate synthetic examples of the minority fraud class.

This helped the models learn from the underrepresented fraud transactions while preventing data leakage into the test set.

### Model Development
Two classification models were developed:

1. Logistic Regression
2. Random Forest Classifier

Pipelines were used to organise preprocessing and model training.

### Cross-Validation and Hyperparameter Tuning
Stratified K-Fold cross-validation and GridSearchCV were used to evaluate model configurations and identify suitable hyperparameters.

ROC-AUC was used as the model selection scoring metric.

## 6. Model Evaluation

The models were evaluated using:

- **Precision:** Measures how many transactions predicted as fraudulent were actually fraudulent.
- **Recall:** Measures how many actual fraudulent transactions the model successfully detected.
- **F1-Score:** Balances precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between legitimate and fraudulent transactions.

### Final Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Precision | 0.0585 | 0.5148 |
| Recall | 0.9184 | 0.8878 |
| F1-Score | 0.1100 | 0.6517 |
| ROC-AUC | 0.9715 | 0.9853 |

## 7. Results and Findings

Random Forest achieved the higher test ROC-AUC of **0.9853**, compared with **0.9715** for Logistic Regression.

Random Forest also achieved higher precision and F1-Score.

Logistic Regression achieved slightly higher recall, meaning it detected a slightly greater proportion of the actual fraudulent transactions.

The results show that Random Forest provided a stronger overall balance between precision and recall, while Logistic Regression was more sensitive to detecting fraud.

## 8. Conclusion

Both machine learning models demonstrated strong ability to distinguish between fraudulent and legitimate transactions.

However, Random Forest achieved better overall performance across most evaluation metrics, particularly precision, F1-Score and ROC-AUC.

Therefore, Random Forest was selected as the stronger-performing model for this project.

This project provided practical experience in handling imbalanced datasets, building machine learning pipelines, applying SMOTE, performing hyperparameter tuning and evaluating classification models.

## 9. Project Files

- `Fraud_detection_pipeline.py` – Python script containing the machine learning workflow.
- `creditcard.csv` – Dataset used for the project.
- `model_performance_comparison.png` – Model performance comparison.
- `roc_curve_comparison.svg` – ROC curve comparison.
- `confusion_matrix_comparison.svg` – Confusion matrix comparison.
- `final_model_comparison.csv` – Final model evaluation results.

## 10. Future Improvements

- Explore additional machine learning algorithms.
- Experiment with different approaches to class imbalance.
- Further optimise model performance and computational efficiency.
- Investigate ways to reduce false positive fraud alerts.

This project was developed as part of my data science learning journey.