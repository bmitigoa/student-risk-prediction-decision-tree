# Import pandas for handling data
import pandas as pd

# Import matplotlib for plotting graphs
import matplotlib.pyplot as plt

# Import function to split data into train and test sets
from sklearn.model_selection import train_test_split

# Import Decision Tree model and text exporter
from sklearn.tree import DecisionTreeClassifier, export_text

# Import evaluation metrics
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =============================
# 1. LOAD DATA
# =============================

# Read the CSV file
data = pd.read_csv("StudentPerformanceFactors.csv")

# Print confirmation
print("Dataset Loaded Successfully\n")

# Show first five rows
print(data.head())

# Print dataset shape
print("\nDataset Shape:")
print(data.shape)

# Print columns
print("\nColumns:")
print(data.columns.tolist())

# Print missing values
print("\nMissing Values:")
print(data.isnull().sum())


# =============================
# 2. HANDLE MISSING VALUES
# =============================

# Fill missing values in text columns with mode
for col in data.select_dtypes(include=["object"]).columns:
    data[col] = data[col].fillna(data[col].mode()[0])

# Fill missing values in numeric columns with median
for col in data.select_dtypes(include=["int64", "float64"]).columns:
    data[col] = data[col].fillna(data[col].median())

# Confirm missing values are gone
print("\nMissing Values After Cleaning:")
print(data.isnull().sum())


# =============================
# 3. CREATE TARGET VARIABLE
# =============================

# Create classification target
data["Risk_Level"] = data["Exam_Score"].apply(
    lambda x: "At Risk" if x < 65 else "Not At Risk"
)

# Print target distribution
print("\nRisk Level Distribution:")
print(data["Risk_Level"].value_counts())


# =============================
# 4. VISUALIZATIONS
# =============================

# Histogram of exam scores
plt.figure(figsize=(8, 5))
plt.hist(data["Exam_Score"], bins=20, edgecolor="black")
plt.title("Distribution of Exam Scores")
plt.xlabel("Exam Score")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("exam_score_distribution.png")
plt.show()

# Risk level bar chart
risk_counts = data["Risk_Level"].value_counts()
plt.figure(figsize=(6, 4))
plt.bar(risk_counts.index, risk_counts.values, edgecolor="black")
plt.title("Risk Level Distribution")
plt.xlabel("Risk Level")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig("risk_level_distribution.png")
plt.show()

# Hours studied vs exam score
plt.figure(figsize=(8, 5))
plt.scatter(data["Hours_Studied"], data["Exam_Score"])
plt.title("Hours Studied vs Exam Score")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.tight_layout()
plt.savefig("hours_vs_exam_score.png")
plt.show()

# Attendance vs exam score
plt.figure(figsize=(8, 5))
plt.scatter(data["Attendance"], data["Exam_Score"])
plt.title("Attendance vs Exam Score")
plt.xlabel("Attendance")
plt.ylabel("Exam Score")
plt.tight_layout()
plt.savefig("attendance_vs_exam_score.png")
plt.show()

# Sleep hours vs exam score
plt.figure(figsize=(8, 5))
plt.scatter(data["Sleep_Hours"], data["Exam_Score"])
plt.title("Sleep Hours vs Exam Score")
plt.xlabel("Sleep Hours")
plt.ylabel("Exam Score")
plt.tight_layout()
plt.savefig("sleep_vs_exam_score.png")
plt.show()


# =============================
# 5. PREPARE FEATURES AND TARGET
# =============================

# Features
X = data.drop(columns=["Exam_Score", "Risk_Level"])

# Target
y = data["Risk_Level"]

# Convert all categorical columns into numeric dummy variables
X = pd.get_dummies(X, drop_first=True)

# Convert target to numeric
y = y.map({"At Risk": 0, "Not At Risk": 1})

# Print feature columns after encoding
print("\nEncoded Feature Columns:")
print(X.columns.tolist())


# =============================
# 6. SPLIT DATA
# =============================

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# =============================
# 7. TRAIN MODEL
# =============================

# Create Decision Tree model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)


# =============================
# 8. MAKE PREDICTIONS
# =============================

# Predict test data
y_pred = model.predict(X_test)


# =============================
# 9. EVALUATE MODEL
# =============================

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:")
print(accuracy)

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)


# =============================
# 10. PLOT CONFUSION MATRIX
# =============================

# Plot confusion matrix
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks([0, 1], ["At Risk", "Not At Risk"], rotation=45)
plt.yticks([0, 1], ["At Risk", "Not At Risk"])

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# =============================
# 11. PRINT TREE RULES
# =============================

# Print decision tree rules
print("\nDecision Tree Rules:\n")
print(export_text(model, feature_names=list(X.columns)))


# =============================
# 12. FEATURE IMPORTANCE
# =============================

# Create feature importance table
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

# Print top features
print("\nTop Important Features:\n")
print(importance.head(10))

# Plot feature importance
top_features = importance.head(10)

plt.figure(figsize=(10, 6))
plt.barh(top_features["Feature"], top_features["Importance"], edgecolor="black")
plt.gca().invert_yaxis()
plt.title("Top 10 Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()