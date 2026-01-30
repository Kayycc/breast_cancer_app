import pandas as pd
import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load dataset
data = load_breast_cancer()

# 2. Select only the first 6 features for simplicity
# Features: [mean radius, mean texture, mean perimeter, mean area, mean smoothness, mean compactness]
X = data.data[:, :6]
y = data.target

# 3. Split data (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the model (Logistic Regression)
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

# 5. Check accuracy
y_pred = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# 6. Save the model to a file
with open('cancer_model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model saved as cancer_model.pkl")