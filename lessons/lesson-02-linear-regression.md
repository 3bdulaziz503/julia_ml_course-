# Lesson 02 — Linear Regression

## 1. Learning Objectives

By completing this lesson, we learned how to:

- Understand the concept of Linear Regression.
- Understand the mathematical equation of a linear regression model.
- Explain the role of the Intercept and Slope.
- Calculate predictions using model parameters.
- Understand the Cost Function and Mean Squared Error (MSE).
- Understand the Gradient Descent optimization algorithm.
- Train a Linear Regression model using Julia.
- Evaluate model performance using training and testing data.
- Understand model generalization and predictions on unseen data.

---

## 2. Introduction to Linear Regression

Linear Regression is a supervised Machine Learning algorithm used to predict continuous numerical values.

It attempts to identify a linear relationship between one or more input features and a numerical target.

### Example

Predicting house prices based on house area.

- **Input Feature (X):** House Area in square meters.
- **Target (Y):** House Price in Saudi Riyals.

The model learns a relationship between house area and price using training data.

After training, it can use this relationship to predict prices for new house areas.

### Simple Linear Regression

Simple Linear Regression uses one input feature to predict a target value.

---

## 3. Linear Regression Equation

The mathematical equation of Simple Linear Regression is:

\[
y = b_0 + b_1x
\]

Where:

- \(y\): Predicted target value.
- \(x\): Input feature.
- \(b_0\): Intercept.
- \(b_1\): Slope.

### 3.1 Intercept

The Intercept represents the predicted value of \(y\) when \(x = 0\).

### 3.2 Slope

The Slope represents the expected change in the predicted target value when the input feature increases by one unit.

### Example

Consider the following parameters:

```julia
b0 = 50000
b1 = 2000

areas = [80, 100, 120, 140, 160]

predictions = b0 .+ b1 .* areas
```

The model equation is:

\[
Price = 50000 + 2000 \times Area
\]

For a house with an area of 100 m²:

\[
Price = 50000 + 2000(100)
\]

\[
Price = 250000 \ SAR
\]

### 3.3 Comparing Different Slopes

A larger slope means that the predicted target value changes more rapidly as the input feature increases.

For example, using the same intercept:

| Slope | Prediction at 100 m² |
|---:|---:|
| 1,000 | 150,000 SAR |
| 2,000 | 250,000 SAR |
| 3,000 | 350,000 SAR |

Project file:

`src/linear_regression_parameters.jl`

---

## 4. Cost Function — Mean Squared Error

A Linear Regression model needs a way to measure how far its predictions are from the actual target values.

One commonly used measure is the Mean Squared Error (MSE).

### 4.1 MSE Formula

\[
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

Where:

- \(n\): Number of samples.
- \(y_i\): Actual value.
- \(\hat{y}_i\): Predicted value.

### 4.2 Understanding the Calculation

The MSE calculation involves three main operations:

1. Calculate the difference between actual and predicted values.
2. Square each difference.
3. Calculate the average of the squared errors.

### 4.3 Julia Implementation

```julia
actual_prices = [210000, 250000, 290000, 330000, 370000]

predicted_prices = [212000, 248000, 293000, 327000, 365000]

residuals = actual_prices .- predicted_prices

squared_errors = residuals .^ 2

mse = sum(squared_errors) / length(actual_prices)
```

The MSE measures the average squared prediction error.

A lower MSE generally indicates that predictions are closer to the actual values on the evaluated dataset.

However, MSE is sensitive to large errors because the differences are squared.

Project file:

`src/linear_regression_mse.jl`

---

## 5. Gradient Descent

Gradient Descent is an optimization algorithm used to find model parameters that minimize a Cost Function.

In Linear Regression, it can be used to optimize the Intercept and Slope.

### 5.1 Initial Parameters

The algorithm starts with initial parameter values:

\[
b_0 = 0
\]

\[
b_1 = 0
\]

### 5.2 Calculate Predictions

For each input value:

\[
\hat{y}_i = b_0 + b_1x_i
\]

### 5.3 Calculate Gradients

For the Mean Squared Error Cost Function, the gradients are:

\[
\frac{\partial MSE}{\partial b_0}
=
\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
\]

\[
\frac{\partial MSE}{\partial b_1}
=
\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)x_i
\]

### 5.4 Update Parameters

The parameters are updated using:

\[
b_0 = b_0 - \alpha \frac{\partial MSE}{\partial b_0}
\]

\[
b_1 = b_1 - \alpha \frac{\partial MSE}{\partial b_1}
\]

Where:

- \(\alpha\): Learning Rate.
- The gradients indicate the direction and rate of change of the Cost Function.

### 5.5 Learning Rate

The Learning Rate controls the size of each parameter update.

- A very small learning rate may result in slow convergence.
- A very large learning rate may cause unstable updates or prevent convergence.
- An appropriate learning rate helps the algorithm approach a minimum efficiently.

### 5.6 Julia Implementation

The experiment uses the following training data:

```julia
X = [1.0, 2.0, 3.0, 4.0, 5.0]
Y = [3.0, 5.0, 7.0, 9.0, 11.0]
```

The training function initializes the parameters and applies gradient updates over multiple iterations.

```julia
learning_rate = 0.01
iterations = 1000

b0 = 0.0
b1 = 0.0

n = length(X)

for iteration in 1:iterations

    predictions = b0 .+ b1 .* X

    db0 = (2 / n) * sum(predictions .- Y)
    db1 = (2 / n) * sum((predictions .- Y) .* X)

    b0 -= learning_rate * db0
    b1 -= learning_rate * db1

end
```

Project file:

`src/gradient_descent.jl`

---

## 6. Implementing Linear Regression

Linear Regression parameters can be estimated using different methods, including Gradient Descent and the Least Squares Method.

The previous section demonstrated Gradient Descent as an independent educational experiment.

In this section, we introduce another approach: the Least Squares Method.

For the final model training experiment in this lesson, we use the Least Squares Method rather than Gradient Descent.

Julia can solve the least-squares problem directly using the backslash operator.

### 6.1 Prepare the Training Matrix

The linear regression equation is:

\[
y = b_0 + b_1x
\]

We construct a matrix containing a column of ones and the input feature values:

```julia
A = hcat(ones(length(X)), X)
```

### 6.2 Estimate Model Parameters

```julia
parameters = A \ Y

b0 = parameters[1]
b1 = parameters[2]
```

The backslash operator solves the least-squares problem and returns the estimated parameters.

### 6.3 Prediction Function

After obtaining the parameters, predictions can be calculated using:

```julia
function predict(X, b0, b1)
    return b0 .+ b1 .* X
end
```

This implementation uses the estimated Intercept and Slope to calculate predicted values.

**Important distinction:**

- **Gradient Descent:** An iterative optimization algorithm demonstrated separately in `src/gradient_descent.jl`.
- **Least Squares:** The parameter estimation method used in the final model training experiment in `src/linear_regression_model.jl`.

These are two different approaches to estimating Linear Regression parameters. The Gradient Descent experiment is not an intermediate stage of the final Least Squares model.

---

## 7. Model Training and Evaluation

A model should be trained using training data and evaluated using data that was not used during training.

### 7.1 Training Dataset

The experiment uses the following dataset:

```julia
X = [80.0, 90.0, 100.0, 110.0, 120.0]

Y = [210000.0, 225000.0, 245000.0, 260000.0, 275000.0]
```

Where:

- `X` represents house areas.
- `Y` represents actual house prices.

### 7.2 Dataset Splitting

The dataset is divided into:

- Training samples: First four observations.
- Testing samples: Last observation.

```julia
X_train = X[1:4]
Y_train = Y[1:4]

X_test = X[5:5]
Y_test = Y[5:5]
```

The model is trained using only the training data.

### 7.3 Training Function

```julia
function train_linear_regression(X, Y)

    A = hcat(ones(length(X)), X)

    parameters = A \ Y

    b0 = parameters[1]
    b1 = parameters[2]

    return b0, b1

end
```

### 7.4 Model Evaluation

The model calculates predictions and evaluates them using MSE.

```julia
function calculate_mse(actual, predicted)
    return mean((actual .- predicted) .^ 2)
end

function evaluate_model(X, Y, b0, b1)

    predictions = predict(X, b0, b1)

    mse = calculate_mse(Y, predictions)

    return predictions, mse

end
```

Two evaluation results are calculated:

- Training MSE: Measures prediction error on the training dataset.
- Testing MSE: Measures prediction error on the testing dataset.

Project file:

`src/linear_regression_model.jl`

---

## 8. Model Generalization and Unseen Data

Model Generalization refers to the ability of a trained model to make useful predictions on data that was not used during training.

A model should not simply reproduce the training examples; it should learn a relationship that can also be useful for new observations.

### 8.1 Training vs Testing

| Dataset | Purpose |
|---|---|
| Training Set | Used to estimate model parameters. |
| Testing Set | Used to evaluate predictions on unseen observations. |

### 8.2 Why Testing Data Matters

A model may perform well on its training data but produce less accurate predictions on unseen data.

Testing helps us examine whether the learned relationship performs reasonably outside the training observations.

### 8.3 Important Consideration

The testing dataset in this experiment contains only one observation.

Therefore, its evaluation result is useful for demonstrating the testing process, but it is not sufficient to establish reliable statistical evidence of model generalization.

Project file:

`src/linear_regression_model.jl`

---

## 9. Experimental Results

The final experiment trains a Linear Regression model using four observations and evaluates it using one unseen observation.

### 9.1 Model Parameters

The trained model produced:

| Parameter | Value |
|---|---:|
| Intercept (b0) | 73,500 |
| Slope (b1) | 1,700 |

The resulting model equation is:

\[
Price = 73500 + 1700 \times Area
\]

### 9.2 Training Evaluation

| Metric | Result |
|---|---:|
| Training MSE | 1,250,000 |

### 9.3 Testing Evaluation

| Metric | Result |
|---|---:|
| Testing MSE | 6,250,000 |

### 9.4 Unseen Data Prediction

| Metric | Result |
|---|---:|
| House Area | 120 m² |
| Actual Price | 275,000 SAR |
| Predicted Price | 277,500 SAR |
| Absolute Error | 2,500 SAR |
| Absolute Percentage Error | Approximately 0.91% |

### 9.5 Results Interpretation

The model predicted a price of 277,500 SAR for a house with an area of 120 m², while the actual price in the dataset was 275,000 SAR.

The absolute prediction error was 2,500 SAR.

The Testing MSE was higher than the Training MSE. This indicates that the squared prediction error on the single testing observation was greater than the average squared error on the training observations.

However, because the testing set contains only one sample, this difference should not be used alone to conclude that the model is overfitting.

### 9.6 Experimental Limitations

- The dataset contains only five observations.
- The testing set contains only one observation.
- The dataset is educational and does not represent a verified real-world property market.
- A single testing observation cannot provide a reliable estimate of generalization performance.
- The experiment demonstrates the mechanics of Linear Regression rather than establishing a production-ready prediction model.

---

## 10. Key Takeaways

After completing this lesson, we understand that:

1. Linear Regression is a supervised learning algorithm used to predict continuous numerical values.
2. The Intercept and Slope define the linear relationship between an input feature and the predicted target.
3. The Cost Function measures prediction errors.
4. Mean Squared Error calculates the average squared prediction error.
5. Gradient Descent optimizes model parameters through iterative updates.
6. The Least Squares Method can estimate Linear Regression parameters directly.
7. Training and testing datasets have different purposes.
8. Testing on unseen data helps evaluate model performance beyond the training observations.
9. The size and quality of a dataset affect how confidently we can interpret evaluation results.
10. Julia provides mathematical operations and tools for implementing Linear Regression.

---

## 11. References

### Learning Resource

**Tutorial Series 05 | Julia Machine Learning for Beginners**

YouTube Playlist:

https://www.youtube.com/playlist?list=PLhQ2JMBcfAsi76O13sJzk4LXA_mu5sd9E

### Julia Documentation

https://docs.julialang.org/

### Project Repository

https://github.com/3bdulaziz503/julia_ml_course-

---

**Lesson 02 Status: Documentation Review**

Next Lesson: **Lesson 03 — Logistic Regression**