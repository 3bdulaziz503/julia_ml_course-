
# ==========================================
# Lesson 02: Linear Regression
# Step 5: Gradient Descent
# ==========================================

# 1. Define training data

X = [1.0, 2.0, 3.0, 4.0, 5.0]
Y = [3.0, 5.0, 7.0, 9.0, 11.0]

# 2. Define Gradient Descent function

function train_linear_regression(X, Y)

    # Initialize model parameters

    b0 = 0.0
    b1 = 0.0

    # Define hyperparameters

    learning_rate = 0.01
    iterations = 1000

    # Calculate initial MSE

    predictions = b0 .+ b1 .* X
    initial_mse = sum((Y .- predictions) .^ 2) / length(Y)

    println("========== INITIAL MODEL ==========")
    println("Intercept: ", b0)
    println("Slope: ", b1)
    println("Initial MSE: ", initial_mse)

    # Apply Gradient Descent

    n = length(X)

    for iteration in 1:iterations

        # Calculate predictions

        predictions = b0 .+ b1 .* X

        # Calculate gradients

        db0 = (2 / n) * sum(predictions .- Y)
        db1 = (2 / n) * sum((predictions .- Y) .* X)

        # Update parameters

        b0 -= learning_rate * db0
        b1 -= learning_rate * db1

    end

    # Calculate final predictions and MSE

    final_predictions = b0 .+ b1 .* X
    final_mse = sum((Y .- final_predictions) .^ 2) / n

    # Display final results

    println("\n========== TRAINED MODEL ==========")
    println("Intercept: ", b0)
    println("Slope: ", b1)
    println("Final MSE: ", final_mse)

    println("\n========== PREDICTIONS ==========")

    for i in eachindex(X)
        println("X: ", X[i])
        println("Actual Y: ", Y[i])
        println("Predicted Y: ", final_predictions[i])
        println("--------------------------------")
    end

end

# 3. Train the model

train_linear_regression(X, Y)