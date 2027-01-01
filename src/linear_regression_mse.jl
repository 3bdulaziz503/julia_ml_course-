# ==========================================
# Lesson 02: Linear Regression
# Step 4: Cost Function - Mean Squared Error
# ==========================================

# 1. Define actual values

actual_prices = [210000, 250000, 290000, 330000, 370000]

# 2. Define predicted values

predicted_prices = [212000, 248000, 293000, 327000, 365000]

# 3. Calculate residuals

residuals = actual_prices .- predicted_prices

# 4. Calculate squared errors

squared_errors = residuals .^ 2

# 5. Calculate Mean Squared Error

mse = sum(squared_errors) / length(actual_prices)

# 6. Display results

println("========== ACTUAL AND PREDICTED PRICES ==========")

for i in eachindex(actual_prices)
    println("Actual Price: ", actual_prices[i], " SAR")
    println("Predicted Price: ", predicted_prices[i], " SAR")
    println("Residual: ", residuals[i], " SAR")
    println("Squared Error: ", squared_errors[i])
    println("----------------------------------------")
end

println("\n========== MODEL EVALUATION ==========")

println("Mean Squared Error (MSE): ", mse)