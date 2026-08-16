import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, MinMaxScaler

df = pd.read_csv('19/hepatitis_csv.csv')

df.isna().sum().sum()
df.duplicated().sum()
df.shape

#df.info()
#print(df.sample())
# -----------------------------------------------------------
# 1. Encode Gender (male=1, female=0)
# -----------------------------------------------------------
df['sex'] = df['sex'].str.lower().map({'male': 1, 'female': 0})

# -----------------------------------------------------------
# 2. Convert True/False medical columns → 0/1
# -----------------------------------------------------------
bool_cols = [
    'steroid','antivirals','fatigue','malaise','anorexia','liver_big','liver_firm',
    'spleen_palpable','spiders','ascites','varices','histology'
]
for col in bool_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.lower()
        .map({'true': 1, 'false': 0, 'nan': np.nan})
    )
# -----------------------------------------------------------
# 3. Encode target column (Option A: live=1, die=0)
# -----------------------------------------------------------
df['class'] = df['class'].str.lower().map({'live': 1, 'die': 0})

# -----------------------------------------------------------
# 4. Fill missing numeric values using median
# -----------------------------------------------------------
num_cols = df.select_dtypes(include=['float64','int64']).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

#print(df.head())
#print(df.sample())

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Correlation Heatmap of Hepatitis Dataset")

plt.tight_layout()
plt.savefig("Fig2_Correlation_Heatmap.png", dpi=300)
plt.show()



"""
# Select some numerical columns for outlier detection
important_features = [
    'age', 'bilirubin', 'alk_phosphate',
    'sgot', 'albumin', 'protime'
]

plt.figure(figsize=(12, 6))
sns.boxplot(data=df[important_features])
plt.xticks(rotation=45)
plt.title("Box Plot of Key Clinical Features")

plt.tight_layout()
plt.savefig("Fig3_Boxplot_Key_Features.png", dpi=300)
plt.show()


# Histogram of the dataset
plt.figure(figsize=(14, 10))
df.hist(bins=20)
plt.suptitle("Histogram Distribution of Hepatitis Dataset Features", fontsize=14)
plt.tight_layout()

# Save image
plt.savefig("Fig1_Histogram_Hepatitis.png", dpi=300)
plt.show()

plt.figure(figsize=(6, 5))
plt.hist(df[df['class'] == 1]['bilirubin'], bins=15, alpha=0.7, label='Live')
plt.hist(df[df['class'] == 0]['bilirubin'], bins=15, alpha=0.7, label='Die')

plt.xlabel("Bilirubin Level")
plt.ylabel("Frequency")
plt.legend()
plt.title("Bilirubin Distribution by Survival Outcome")

plt.tight_layout()
plt.savefig("Fig4_Bilirubin_vs_Survival.png", dpi=300)
plt.show()

"""
# ------------------------------
# Split features and target
# ------------------------------
X = df.drop("class", axis=1)
y = df["class"]

# ------------------------------
# Train-test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# Feature Scaling
# ------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------------------
# Function to evaluate models
# ------------------------------
def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
    print(f"Precision: {precision_score(y_test, y_pred):.2f}")
    print(f"Recall: {recall_score(y_test, y_pred):.2f}")
    print(f"F1 Score: {f1_score(y_test, y_pred):.2f}")
   # print("Confusion Matrix:")
   # print(confusion_matrix(y_test, y_pred))
   # print("-" * 40)

# ------------------------------
# 1. Logistic Regression
# ------------------------------
print("📌 Logistic Regression Results")
log_reg = LogisticRegression()
log_reg.fit(X_train, y_train)
evaluate(log_reg, X_test, y_test)

print("Model Trained")

# ------------------------------
# 2. Random Forest Classifier
# ------------------------------
print("📌 Random Forest Results")
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
evaluate(rf, X_test, y_test)

# ------------------------------
# 3. Support Vector Machine (SVM)
# ------------------------------
print("📌 SVM Results")
svm = SVC(kernel="rbf", probability=True)
svm.fit(X_train, y_train)
evaluate(svm, X_test, y_test)

# ------------------------------
# 4. Gradient Boosting Classifier
# ------------------------------
print("📌 Gradient Boosting Results")
gb = GradientBoostingClassifier()
gb.fit(X_train, y_train)
evaluate(gb, X_test, y_test)

# Save the trained model
with open("hepatitis_model.pkl", "wb") as f:
    pickle.dump(log_reg, f)

# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# LOAD AND USE ANYWHERE
model = pickle.load(open("hepatitis_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

#df.info()

new_patient_live = [[
    80, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 
    1.2, 85, 30, 4.0, 80, 0, 0
]]

new_patient_die= [[
    65,   # age (older age increases risk)
    1,    # sex (male)
    0,    # steroid
    0,    # antivirals
    1,    # fatigue
    1,    # malaise
    1,    # anorexia
    1,    # liver_big
    1,    # liver_firm
    1,    # spleen_palpable
    1,    # spiders
    1,    # ascites (very strong reason for death)
    1,    # varices (very strong reason)
    4.5,  # bilirubin (high → bad)
    200,  # alk_phosphate (very high)
    300,  # sgot (extremely high → liver failure)
    2.5,  # albumin (low → bad)
    70,   # protime (high → bad)
    1     # histology
]]

scaled = scaler.transform(new_patient_live)
prediction = model.predict(scaled)[0]

if prediction == 1:
    print("Patient Will LIVE")
else:
    print("Patient May DIE")
