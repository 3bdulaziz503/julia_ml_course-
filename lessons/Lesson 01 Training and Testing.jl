# ==========================================
# Lesson 01: Training and Testing
# Step 4: Dataset Splitting
# ==========================================

# 1. Create a sample dataset
X = [
    100
    110
    120
    130
    140
    150
    160
    170
    180
    190
]

Y = [
    200000
    220000
    240000
    260000
    280000
    300000
    320000
    340000
    360000
    380000
]

# 2. Define the training ratio
train_ratio = 0.8

# 3. Calculate the number of training samples
n_samples = length(X)
n_train = floor(Int, train_ratio * n_samples)

# 4. Split the dataset
X_train = X[1:n_train]
Y_train = Y[1:n_train]

X_test = X[n_train+1:end]
Y_test = Y[n_train+1:end]

# 5. Display dataset information
println("Total Samples: ", n_samples)

println("Training Samples: ", length(X_train))
println("Testing Samples: ", length(X_test))

println("Training Features: ", X_train)
println("Testing Features: ", X_test)