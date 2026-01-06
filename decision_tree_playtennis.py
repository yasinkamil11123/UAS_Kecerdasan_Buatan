# =========================
# 1. Import Library
# =========================
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# =========================
# 2. Load dan Eksplorasi Dataset
# =========================
data = pd.read_csv("playtennis.csv")

print("Data Awal:")
print(data.head())

print("\nInfo Dataset:")
print(data.info())

# =========================
# 3. Preprocessing Data
# =========================

# Cek missing value
print("\nMissing Value:")
print(data.isnull().sum())

# Encoding data kategorikal
encoder = LabelEncoder()
for col in data.columns:
    data[col] = encoder.fit_transform(data[col])

print("\nData Setelah Encoding:")
print(data.head())

# =========================
# 4. Split Data
# =========================
X = data.drop("PlayTennis", axis=1)
y = data["PlayTennis"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 5. Build Model Decision Tree
# =========================
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# 6. Evaluasi Model
# =========================
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =========================
# 7. Visualisasi Decision Tree
# =========================
plt.figure(figsize=(15, 8))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True
)
plt.show()
