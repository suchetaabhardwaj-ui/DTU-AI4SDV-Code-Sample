## Other training methods to train the model
"""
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
"""