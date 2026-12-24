# Supervised Machine Learning

รวมแบบฝึกหัดและแล็บปฏิบัติการสำหรับวิชา **Supervised Machine Learning** *(เลขลำดับแล็บอ้างอิงตาม Coursera โดย Lab 01 เป็นบทนำการใช้งาน Python/Jupyter)*

## Contents
- [lab2_model_representation.ipynb](./lab2_model_representation.ipynb) — Model Representation: Linear Regression with One Variable (Housing Price Prediction)
- [lab3_cost_function.ipynb](./lab3_cost_function.ipynb) — Cost Function: Squared Error Cost, Interactive Slider, Contour Plot & 3D Surface
- [lab4_gradient_descent.ipynb](./lab4_gradient_descent.ipynb) — Gradient Descent: Batch Gradient Descent, Quiver Plot, Interactive Path & Learning Rate
- [lab5_numpy_vectorization.ipynb](./lab5_numpy_vectorization.ipynb) — Python, NumPy & Vectorization: 1-D Vectors, 2-D Matrices, Indexing/Slicing, Dot Product & Speed Benchmark
- [lab6_multiple_variable_linear_regression.ipynb](./lab6_multiple_variable_linear_regression.ipynb) — Multiple Variable Linear Regression: Multiple Features, Vectorized Prediction, Cost & Gradient Descent
- [lab7_feature_scaling_and_learning_rate.ipynb](./lab7_feature_scaling_and_learning_rate.ipynb) — Feature Scaling & Learning Rate: Z-score Normalization, Convergence Diagnosis & Cost Contours
- [lab8_feature_engineering_poly_reg.ipynb](./lab8_feature_engineering_poly_reg.ipynb) — Feature Engineering & Polynomial Regression: Non-linear Features, Scaling & Degree-13 Fit
- [lab9_sklearn_linear_regression.ipynb](./lab9_sklearn_linear_regression.ipynb) — Linear Regression using Scikit-Learn: StandardScaler & SGDRegressor
- [lab10_sklearn_normal_equation.ipynb](./lab10_sklearn_normal_equation.ipynb) — Linear Regression using Scikit-Learn: Closed-Form / Normal Equation (`LinearRegression`)
- [lab11_classification.ipynb](./lab11_classification.ipynb) — Classification: Binary Classification, Interactive Click-to-Add-Point & Why Linear Regression Fails
- [lab12_logistic_regression_sigmoid.ipynb](./lab12_logistic_regression_sigmoid.ipynb) — Logistic Regression & Sigmoid Function: `np.exp()`, `sigmoid(z)` & Interactive Plot
- [lab13_decision_boundary.ipynb](./lab13_decision_boundary.ipynb) — Decision Boundary: Linear (`x0 + x1 = 3`), Interactive Sliders & Non-linear Circle Boundary
- [lab14_logistic_loss.ipynb](./lab14_logistic_loss.ipynb) — Logistic Loss Function: Non-convex Squared Error vs Convex Logistic Cost (3D Plotly Surfaces)
- [lab15_logistic_cost_function.ipynb](./lab15_logistic_cost_function.ipynb) — Cost Function for Logistic Regression: Binary Cross-Entropy Implementation & Boundary Comparison
- [lab16_logistic_gradient_descent.ipynb](./lab16_logistic_gradient_descent.ipynb) — Gradient Descent for Logistic Regression: 2-D Decision Boundary, Probability Heatmap & Interactive Contour Explorer
- [lab17_sklearn_logistic_regression.ipynb](./lab17_sklearn_logistic_regression.ipynb) — Logistic Regression using Scikit-Learn: `.fit()`, `.predict()`, `.predict_proba()`, `.score()` & Decision Boundary
- [Midterm.ipynb](./Midterm.ipynb) — Midterm Practice Lab: Linear Regression with One Variable (Restaurant Franchise Profit Prediction)
- [Homework/Homework1.py](./Homework/Homework1.py) — Homework 1: Vectorized Cost Function & Gradient Descent (Interactive 3-Panel Dashboard)

## Slides
- [Slides/C1_W1.pdf](./Slides/C1_W1.pdf) — Week 1: Introduction, Linear Regression with One Variable, Cost Function & Gradient Descent
- [Slides/C1_W2.pdf](./Slides/C1_W2.pdf) — Week 2: Multiple Features, Vectorization, Feature Scaling, Feature Engineering & Polynomial Regression
- [Slides/C1_W3.pdf](./Slides/C1_W3.pdf) — Week 3: Classification, Logistic Regression, Decision Boundary, Cost Function, Overfitting & Regularization

## Requirements
```bash
pip install -r requirements.txt
```
หรือติดตั้งโดยตรง:
```bash
pip install "numpy>=1.24" "matplotlib>=3.5" jupyter "plotly>=5" "nbformat>=4.2.0" ipympl "scikit-learn>=1.3"
```

## How to Run
1. เปิดโฟลเดอร์นี้ใน **VS Code** หรือ **JupyterLab**
2. เลือก Python Kernel ที่ติดตั้งแพ็กเกจใน `requirements.txt` ไว้แล้ว
3. กด **Restart Kernel → Run All** เพื่อให้กราฟโต้ตอบ (`Plotly` และ `ipympl`) แสดงผลครบทุก Cell
