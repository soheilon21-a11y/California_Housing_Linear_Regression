# 🏡 Linear Regression Model for California Housing Prices

## 🔑 Project Overview
This project implements a simple *Linear Regression model* using Python and *scikit-learn* to predict median house values in California based on features such as population, median income, and housing proximity to the sea.

The model is built using an *Agent-Driven Development* approach, ensuring reproducibility and adherence to best practices in machine learning.


[Image of Model Validation Strategy Diagram]


---

## ⚙ Installation
To run this script, you need to install the following libraries. It is highly recommended to use a virtual environment (venv) for dependency management:

```bash
pip install scikit-learn numpy pandas matplotlib

🚀 How to Run the Code
1. Ensure all required packages are installed (see Installation).

2. Open your terminal in the project directory (PYTHON NOTE).

3. Execute the main Python script:
python my_first_agent_regression.py

(This command will train the model, evaluate performance, and generate a scatter plot showing the regression line.)

📊 Key Results (Model Performance)
The model was validated using an 80/20 train/test split (with random_state=42). The following metrics were obtained upon evaluation:
Metric           Result           Interpretation

Mean             [0.527]          Measures the average squared difference between
Squared                           the estimated values and the actual value.
Error(MSE)

R-squared        [0.598]          Indicates that approximately 60% of the variance in housing 
Score (R²)                        prices is explained by the model.

(Note: Replace the bracketed placeholder values, [0.527] and [0.598], with the exact numbers you saw in your terminal output.)

📄 Documentation
A detailed technical report explaining the Model Validation Strategy, including the purpose of train_test_split and random_state, is provided in the Report_ML_California.md file.