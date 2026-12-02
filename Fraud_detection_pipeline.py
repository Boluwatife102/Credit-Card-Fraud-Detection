#1. import libraries
import time
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   

import matplotlib.pyplot as plt


from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, accuracy_score,
    RocCurveDisplay, ConfusionMatrixDisplay)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE


#2. Load the dataset
df = pd.read_csv("creditcard.csv")

print(df.shape)
df.info()
print("Missing values:", df.isnull().sum())
print(df['Class'].nunique())
counts =df["Class"].value_counts()
print("\nClass counts (0 = legit, 1 = fraud):")
print(counts)
print(f"fraud Rate: {counts[1] / len(df) * 100:.3f}%")

# X = the clues (features), y = the answer we want to predict
X = df.drop(["Class"], axis = 1)
y = df["Class"]


# 3. Train test split(Prevent data leakage)
# stratify=y keeps the same tiny fraud % in both train and test sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state = 42, stratify=y
    )


# check shape of train and test sample
print(f"\nTrain: {X_train.shape}, frauds = {y_train.sum()}")
print(f"Test : {X_test.shape}, frauds = {y_test.sum()}")



# 4: BUILD THE PIPELINES
# A pipeline = a conveyor belt. Data goes through each step in order.
# During training: scaler learns -> SMOTE creates fake frauds -> model learns.
# During prediction: only scaler + model run (SMOTE is skipped automatically).

#PIPELINE 1: Logistic Regression NEEDS scaling (it is sensitive to big numbers like Amount).
lr_Pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("classifier", LogisticRegression(random_state=42, max_iter=1000))
])

# PIPELINE 2: Random Forest
# Random Forest does not require feature scaling.
rf_Pipeline = Pipeline(steps=[
    ("smote", SMOTE(random_state=42)),
    ("classifier", RandomForestClassifier(random_state=42))
])



# 5. CROSS-VALIDATION STRATEGY
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 6. HYPERPARAMETER TUNING
param_grid_lr = {
    "smote__k_neighbors": [3, 5, 7],
    "classifier__C": [0.01, 0.1, 1.0]
}

# 7. Random Forest parameters
param_grid_rf = {
    "smote__k_neighbors": [3, 5, 7],
    "classifier__max_depth": [ 10, 20, None], 
}

# 8. GRID SEARCH FOR LOGISTIC REGRESSION
start_time = time.time()

grid_lr = GridSearchCV(
    estimator=lr_Pipeline,
    param_grid=param_grid_lr,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    verbose=1
)


# 9. TRAIN LOGISTIC REGRESSION MODEL

grid_lr.fit(X_train, y_train)

# Calculate training time
lr_time = time.time() - start_time

# Display the best parameters
print("\nBest Logistic Regression Parameters:")
print(grid_lr.best_params_)

# Display the best ROC-AUC score
print("\nBest Cross-Validation ROC-AUC:")
print(grid_lr.best_score_)

# Display training time
print(f"\nTraining Time: {lr_time:.2f} seconds")



# 10. PREDICTIONS USING LOGISTIC REGRESSION

best_lr_model = grid_lr.best_estimator_

# Predict the classes (0 = legitimate, 1 = fraud)
y_pred_lr = best_lr_model.predict(X_test)

# Predict fraud probabilities
y_prob_lr = best_lr_model.predict_proba(X_test)[:, 1]

print("\nLogistic Regression predictions completed!")


# 11. EVALUATE LOGISTIC REGRESSION

print("\n===== LOGISTIC REGRESSION EVALUATION =====")

# Calculate evaluation metrics
lr_precision = precision_score(y_test, y_pred_lr)
lr_recall = recall_score(y_test, y_pred_lr)
lr_f1 = f1_score(y_test, y_pred_lr)
lr_roc_auc = roc_auc_score(y_test, y_prob_lr)

# Display results
print(f"Precision: {lr_precision:.4f}")
print(f"Recall:    {lr_recall:.4f}")
print(f"F1-Score:  {lr_f1:.4f}")
print(f"ROC-AUC:   {lr_roc_auc:.4f}")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))

# 12. GRID SEARCH FOR RANDOM FOREST

start_time = time.time()

grid_rf = GridSearchCV(
    estimator=rf_Pipeline,
    param_grid=param_grid_rf,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    verbose=1
)


# 13. TRAIN RANDOM FOREST MODEL

grid_rf.fit(X_train, y_train)

rf_time = time.time() - start_time

print("\nBest Random Forest Parameters:")
print(grid_rf.best_params_)

print("\nBest Cross-Validation ROC-AUC:")
print(grid_rf.best_score_)

print(f"\nTraining Time: {rf_time:.2f} seconds")


# 14. RANDOM FOREST PREDICTIONS

best_rf_model = grid_rf.best_estimator_

y_pred_rf = best_rf_model.predict(X_test)

y_prob_rf = best_rf_model.predict_proba(X_test)[:, 1]

print("\nRandom Forest predictions completed!")

# 15. EVALUATE RANDOM FOREST

rf_precision = precision_score(y_test, y_pred_rf)
rf_recall = recall_score(y_test, y_pred_rf)
rf_f1 = f1_score(y_test, y_pred_rf)
rf_roc_auc = roc_auc_score(y_test, y_prob_rf)

print("\n===== RANDOM FOREST EVALUATION =====")

print(f"Precision: {rf_precision:.4f}")
print(f"Recall:    {rf_recall:.4f}")
print(f"F1-Score:  {rf_f1:.4f}")
print(f"ROC-AUC:   {rf_roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))


# 16. MODEL PERFORMANCE COMPARISON

comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Precision": [lr_precision, rf_precision],
    "Recall": [lr_recall, rf_recall],
    "F1-Score": [lr_f1, rf_f1],
    "ROC-AUC": [lr_roc_auc, rf_roc_auc]
})

print("\n===== MODEL PERFORMANCE COMPARISON =====")
print(comparison.round(4))



# 17. VISUALIZE MODEL PERFORMANCE

metrics = ["Precision", "Recall", "F1-Score", "ROC-AUC"]

lr_scores = [
    lr_precision,
    lr_recall,
    lr_f1,
    lr_roc_auc
]

rf_scores = [
    rf_precision,
    rf_recall,
    rf_f1,
    rf_roc_auc
]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(x - width/2, lr_scores, width, label="Logistic Regression")
plt.bar(x + width/2, rf_scores, width, label="Random Forest")

plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")
plt.title("Logistic Regression vs Random Forest")
plt.xticks(x, metrics)
plt.ylim(0, 1.1)
plt.legend()
plt.tight_layout()

plt.savefig("model_performance_comparison.png", dpi=300)
plt.show()




# 18. ROC CURVE COMPARISON

plt.figure(figsize=(8, 6))

RocCurveDisplay.from_predictions(
    y_test,
    y_prob_lr,
    name="Logistic Regression"
)

RocCurveDisplay.from_predictions(
    y_test,
    y_prob_rf,
    name="Random Forest",
    ax=plt.gca()
)

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig("roc_curve_comparison.svg", format="svg")
plt.show()




# 19. CONFUSION MATRIX VISUALIZATION

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Logistic Regression confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_lr,
    ax=axes[0],
    cmap="Blues",
    colorbar=False
)

axes[0].set_title("Logistic Regression")

# Random Forest confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_rf,
    ax=axes[1],
    cmap="Greens",
    colorbar=False
)

axes[1].set_title("Random Forest")

plt.tight_layout()

plt.savefig("confusion_matrix_comparison.svg", format="svg")
plt.show()




# 20. FINAL MODEL PERFORMANCE SUMMARY

final_results = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Precision": [lr_precision, rf_precision],
    "Recall": [lr_recall, rf_recall],
    "F1-Score": [lr_f1, rf_f1],
    "ROC-AUC": [lr_roc_auc, rf_roc_auc],
    "Training Time (seconds)": [lr_time, rf_time]
})

print("\n===== FINAL MODEL PERFORMANCE SUMMARY =====")
print(final_results.round(4).to_string(index=False))

# Save comparison table
final_results.to_csv("final_model_comparison.csv", index=False)


# 21. SELECT BEST MODEL

if rf_roc_auc > lr_roc_auc:
    print("\nRandom Forest achieved the higher test ROC-AUC.")
else:
    print("\nLogistic Regression achieved the higher test ROC-AUC.")



    # 21. PROJECT CONCLUSION

print("\n===== PROJECT CONCLUSION =====")

print("""
Both Logistic Regression and Random Forest were trained
using SMOTE to address class imbalance.

Random Forest achieved a higher test ROC-AUC of 0.9853
compared with 0.9715 for Logistic Regression.

Random Forest also achieved higher precision and F1-score,
while Logistic Regression achieved slightly higher recall.

Overall, Random Forest demonstrated stronger performance
across most evaluation metrics, although it required
considerably more training time.
""")



