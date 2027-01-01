# ==========================================
# Lesson 02: Linear Regression
# Step 3: Intercept and Slope
# ==========================================

# 1. Define input data

areas = [80, 100, 120, 140, 160]

# 2. Define different model parameters

b0 = 50000
b1 = 2000

# 3. Calculate predictions

predictions = b0 .+ b1 .* areas

# 4. Display model parameters

println("========== MODEL PARAMETERS ==========")

println("Intercept (b0): ", b0)
println("Slope (b1): ", b1)

println("\n========== PREDICTIONS ==========")

for i in eachindex(areas)
    println("Area: ", areas[i], " m²")
    println("Predicted Price: ", predictions[i], " SAR")
    println("--------------------------------")
end

# 5. Compare different slopes

println("\n========== SLOPE COMPARISON ==========")

slopes = [1000, 2000, 3000]

for slope in slopes
    prediction = b0 + slope * 100
    println(
        "Slope: ", slope,
        " | Prediction at 100 m²: ",
        prediction
    )
end