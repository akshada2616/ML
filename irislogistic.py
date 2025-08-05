from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score,recall_score,f1_score,confusion_matrix

# Step 1: Load the Iris dataset
iris = load_iris()
X = iris.data      # Features
y = iris.target    # Labels (0, 1, 2)

# Step 2: Convert it to a binary classification problem
# Let's classify if the flower is Setosa (0) or not (1)
import numpy as np
y_binary = np.where(y == 0, 1, 0)  # 1 for Setosa, 0 for others

# Step 3: Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, random_state=42)

# Step 4: Create and train the model
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 5: Predict on test data
y_pred = model.predict(X_test)

# Step 6: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

# Step 7: Print the results
print("Confusion Matrix:\n", conf_matrix)
print("Accuracy      :", accuracy)
print("Precision     :", precision)
print("Recall        :", recall)
print("F1 Score      :", f1)

# Step 8: Predict probabilities
probabilities = model.predict_proba(X_test)
print("\nPredicted Probabilities:\n", probabilities[:5])