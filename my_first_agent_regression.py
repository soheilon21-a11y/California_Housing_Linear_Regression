"""
Model Validation Strategy

In this script, we use the `train_test_split` function to divide our data into training and testing sets.
This strategy helps us evaluate model performance on unseen data and guards against overfitting.

- We use `train_test_split` from `sklearn.model_selection` to randomly allocate 80% of the samples to training 
  and 20% to testing.
- The `random_state` argument ensures reproducibility. By setting `random_state=42`, we guarantee that every 
  run of the script will produce the same split, leading to consistent results and fair comparisons.

By following this approach, we ensure that our model validation is unbiased, repeatable, and representative 
of its expected performance on new, real-world data.

"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split 
    """[## Model Validation Strategy

The train_test_split function serves as a fundamental component of the model
validation strategy, implementing the holdout validation method. This function
systematically partitions the dataset into distinct subsets for training and
evaluation purposes, ensuring that the model's performance can be assessed
on previously unseen data.

### Purpose of train_test_split:

The train_test_split function randomly divides the input dataset (X) and
corresponding target values (y) into four separate arrays:
* *X_train:* Feature matrix for model training
* *X_test:* Feature matrix for model evaluation
* *y_train:* Target values corresponding to X_train
* *y_test:* Target values corresponding to X_test

This separation is critical for preventing data leakage and *overfitting* 

[Image of Overfitting vs Underfitting Diagram]
, as it ensures that the model is evaluated on data it has never encountered during
training. By maintaining this strict separation, we can obtain an unbiased
estimate of the model's generalization performance on new, unseen data.

The test_size parameter (set to 0.2) specifies that 20% of the dataset will
be allocated to the test set, while the remaining 80% is used for training.
This 80/20 split represents a commonly accepted standard in machine learning
practice.

### Purpose of random_state Parameter:

The random_state parameter (set to 42) controls the random number generator
used for shuffling and splitting the data. This parameter serves several
important purposes:

1.  *Reproducibility:* By setting a fixed random_state value, the data split
    becomes deterministic and reproducible. Every execution of the script will
    produce the exact same train/test split, ensuring consistent results across
    multiple runs. This is essential for scientific rigor and comparing model performance.
2.  *Experimental Control:* Reproducibility allows researchers to isolate the effects of model changes from variations introduced by different data splits.
3.  *Collaboration and Documentation:* A fixed random_state enables team members
    to reproduce each other's results.
4.  *Debugging and Development:* Consistent data splits simplify the debugging process by eliminating variability in the training and test sets.

The value 42 is an arbitrary but commonly used seed value in the machine
learning community.]
    """
from sklearn.metrics import mean_squared_error, r2_score

# 1. Data Loading
california = fetch_california_housing()
X = california.data
y = california.target
feature_names = california.feature_names

# For visualization, use only one feature (e.g., MedInc - median income)
X_one_feature = X[:, [0]]  # just the first feature (MedInc)

# 2. Train/Test Split
# 80% training, 20% test; random_state for reproducibility
X_train, X_test, y_train, y_test = train_test_split(X_one_feature, y, test_size=0.2, random_state=42)

# 3. Model Training
reg = LinearRegression()
reg.fit(X_train, y_train)

# 4. Model Evaluation
y_pred = reg.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Performance:")
print(f"Mean Squared Error: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")

# 5. Plotting Results
plt.figure(figsize=(8,5))
plt.scatter(X_test, y_test, color='blue', label='Actual Values', alpha=0.5)
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted Regression Line')
plt.xlabel('MedInc (Median Income, $10,000s)')
plt.ylabel('Median House Value ($100,000s)')
plt.title('Linear Regression: California Housing (MedInc vs. Value)')
plt.legend()
plt.tight_layout()
plt.show()


