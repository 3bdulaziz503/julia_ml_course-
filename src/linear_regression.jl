
# ==========================================
# Lesson 01: Introduction to Machine Learning
# Step 6: First Practical Experiment
# Linear Regression using Julia
# ==========================================
using Random
using Statistics

# 1. Import required libraries
using Random

# 2. Create a sample dataset
# Area represents house size in square meters.
# Price represents house price in Saudi Riyals.

areas = [
    80, 90, 100, 110, 120,
    130, 140, 150, 160, 170
]

prices = [
    210000, 225000, 245000, 260000, 275000,
    295000, 310000, 325000, 345000, 360000
]

# 3. Display dataset information
println("========== DATASET INFORMATION ==========")

println("Number of Samples: ", length(areas))
println("Number of Features: 1")
println("Feature: House Area")
println("Label: House Price")

# 4. Split the dataset into training and testing sets

Random.seed!(42)

n_samples = length(areas)
train_ratio = 0.8

n_train = floor(Int, train_ratio * n_samples)

indices = randperm(n_samples)

train_indices = indices[1:n_train]
test_indices = indices[n_train+1:end]

X_train = Float64.(areas[train_indices])
Y_train = Float64.(prices[train_indices])

X_test = Float64.(areas[test_indices])
Y_test = Float64.(prices[test_indices])

println("\n========== DATASET SPLIT ==========")

println("Total Samples: ", n_samples)
println("Training Samples: ", length(X_train))
println("Testing Samples: ", length(X_test))

# 5. Prepare the training matrix
# Linear Regression equation:
# y = b0 + b1 * x

A_train = hcat(
    ones(length(X_train)),
    X_train
)

# 6. Train the Linear Regression model
# The backslash operator solves the least-squares problem.

parameters = A_train \ Y_train

b0 = parameters[1]
b1 = parameters[2]

println("\n========== MODEL TRAINING ==========")

println("Intercept (b0): ", round(b0, digits=2))
println("Slope (b1): ", round(b1, digits=2))

println(
    "Model Equation: Price = ",
    round(b0, digits=2),
    " + ",
    round(b1, digits=2),
    " * Area"
)

# 7. Make predictions using the testing data

A_test = hcat(
    ones(length(X_test)),
    X_test
)

Y_pred = A_test * parameters

println("\n========== MODEL PREDICTIONS ==========")

for i in eachindex(Y_test)
    println("House Area: ", X_test[i], " m²")
    println("Actual Price: ", round(Y_test[i], digits=2))
    println("Predicted Price: ", round(Y_pred[i], digits=2))
    println("--------------------------------------")
end

# 8. Evaluate model performance

errors = Y_test .- Y_pred

mae = mean(abs.(errors))
rmse = sqrt(mean(errors .^ 2))

println("\n========== MODEL EVALUATION ==========")

println("Mean Absolute Error (MAE): ", round(mae, digits=2))
println("Root Mean Squared Error (RMSE): ", round(rmse, digits=2))

println("\nExperiment Completed Successfully!")