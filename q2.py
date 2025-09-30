import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# Step 1: Define dataset
cars = {
    "A": [42000, 21500, "Gasoline"],
    "B": [80000, 23000, "Gasoline"],
    "C": [45000, 22500, "Hybrid"],
    "D": [15000, 35000, "Electric"]
}

chosen_car_id = "A"
chosen_car = cars[chosen_car_id]

# Step 2: Preprocess numerical and categorical features
mileages = np.array([cars[c][0] for c in cars]).reshape(-1,1)
prices   = np.array([cars[c][1] for c in cars]).reshape(-1,1)
fuels    = np.array([cars[c][2] for c in cars]).reshape(-1,1)

# Normalize numerical features
scaler = MinMaxScaler()
mileage_scaled = scaler.fit_transform(mileages)
price_scaled   = scaler.fit_transform(prices)

# Encode categorical features
encoder = OneHotEncoder(sparse_output=False)
fuel_encoded = encoder.fit_transform(fuels)

# Combine all features into one array
X = np.hstack([mileage_scaled, price_scaled, fuel_encoded])

# ---------------------------
# Step 3: Build embedding model in tf.keras
# ---------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(4, activation="relu"),   # compress to embedding
    tf.keras.layers.Dense(2, activation=None)      # final embedding (2D)
])

embeddings = model(X)  # shape: (num_cars, 2)

# ---------------------------
# Step 4: Compute similarity (Euclidean distance)
# ---------------------------
chosen_embedding = embeddings[list(cars.keys()).index(chosen_car_id)]

distances = []
for i, car_id in enumerate(cars.keys()):
    if car_id != chosen_car_id:
        dist = tf.norm(chosen_embedding - embeddings[i]).numpy()
        distances.append((car_id, dist))

# Sort by smallest distance
distances.sort(key=lambda x: x[1])

# Get top 3 similar cars
top3 = [car_id for car_id, _ in distances[:3]]
print("Top 3 similar cars:", top3)
