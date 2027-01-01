
# ==========================================
# Lesson 02: Linear Regression
# Step 09: Model Generalization and Unseen Data
# ==========================================

using Statistics

# 1. Prediction Function

function predict(X, b0, b1)
    return b0 .+ b1 .* X
end

# 2. Mean Squared Error Function

function calculate_mse(actual, predicted)
    return mean((actual .- predicted) .^ 2)
end

# 3. Training Function

function train_linear_regression(X, Y)

    # Prepare the training matrix

    A = hcat(ones(length(X)), X)

    # Calculate model parameters

    parameters = A \ Y

    b0 = parameters[1]
    b1 = parameters[2]

    return b0, b1
end

# 4. Model Evaluation Function

function evaluate_model(X, Y, b0, b1)

    predictions = predict(X, b0, b1)

    mse = calculate_mse(Y, predictions)

    return predictions, mse
end

# 5. Create the dataset

X = [80.0, 90.0, 100.0, 110.0, 120.0]

Y = [210000.0, 225000.0, 245000.0, 260000.0, 275000.0]

# 6. Split the dataset

X_train = X[1:4]
Y_train = Y[1:4]

X_test = X[5:5]
Y_test = Y[5:5]

# 7. Train the model

b0, b1 = train_linear_regression(X_train, Y_train)

# 8. Display model parameters

println("========== MODEL PARAMETERS ==========")

println("Intercept: ", round(b0, digits=2))
println("Slope: ", round(b1, digits=2))

# 9. Evaluate Training Data

train_predictions, train_mse = evaluate_model(
    X_train, Y_train, b0, b1
)

println("\n========== TRAINING EVALUATION ==========")

println("Training MSE: ", round(train_mse, digits=2))

# 10. Evaluate Testing Data

test_predictions, test_mse = evaluate_model(
    X_test, Y_test, b0, b1
)

println("\n========== TESTING EVALUATION ==========")

println("Testing MSE: ", round(test_mse, digits=2))

# 11. Display Testing Predictions

println("\n========== UNSEEN DATA PREDICTIONS ==========")

for i in eachindex(X_test)

    println("Area: ", X_test[i], " m²")
    println("Actual Price: ", Y_test[i], " SAR")
    println("Predicted Price: ", round(test_predictions[i], digits=2), " SAR")

    println("--------------------------------")

end