import numpy as np


def sigmoid(z):
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def generate_gps_datasets(n_per_class: int = 150, seed: int = 42):
    rng = np.random.default_rng(seed)

    # Clase 0: América (latitudes ~ [-35, 55], longitudes ~ [-125, -45])
    lat_america = rng.uniform(-35.0, 55.0, size=(n_per_class, 1))
    lon_america = rng.uniform(-125.0, -45.0, size=(n_per_class, 1))
    america = np.hstack([lat_america, lon_america])

    # Clase 1: Europa / Asia / África (latitudes ~ [-30, 60], longitudes ~ [-15, 135])
    lat_eua = rng.uniform(-30.0, 60.0, size=(n_per_class, 1))
    lon_eua = rng.uniform(-15.0, 135.0, size=(n_per_class, 1))
    eua = np.hstack([lat_eua, lon_eua])

    X = np.vstack([america, eua]).astype(np.float64)
    y = np.vstack([
        np.zeros((n_per_class, 1)),
        np.ones((n_per_class, 1)),
    ]).astype(np.float64)

    # Normalizar lat/lon para estabilidad numérica
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-8
    X_norm = (X - mean) / std

    perm = rng.permutation(len(X))
    return X[perm], X_norm[perm], y[perm], mean, std


def train_numpy_mlp(X_norm, y, hidden_units: int = 12, lr: float = 0.05, epochs: int = 1500, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_samples, n_features = X_norm.shape

    W1 = rng.normal(0.0, 0.5, size=(n_features, hidden_units))
    b1 = np.zeros((1, hidden_units))
    W2 = rng.normal(0.0, 0.5, size=(hidden_units, 1))
    b2 = np.zeros((1, 1))

    for _ in range(epochs):
        # Forward
        z1 = X_norm @ W1 + b1
        a1 = np.tanh(z1)
        z2 = a1 @ W2 + b2
        y_hat = sigmoid(z2)

        # Backpropagation (BCE + sigmoide)
        dz2 = (y_hat - y) / n_samples
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * (1.0 - np.tanh(z1) ** 2)
        dW1 = X_norm.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    return W1, b1, W2, b2


def predict_points(points, mean, std, W1, b1, W2, b2):
    pts = np.asarray(points, dtype=np.float64)
    pts_norm = (pts - mean) / std
    a1 = np.tanh(pts_norm @ W1 + b1)
    probs = sigmoid(a1 @ W2 + b2)
    labels = (probs >= 0.5).astype(int)
    return probs, labels


def main():
    X, X_norm, y, mean, std = generate_gps_datasets(n_per_class=150, seed=42)
    W1, b1, W2, b2 = train_numpy_mlp(X_norm, y, hidden_units=12, lr=0.05, epochs=1500, seed=42)

    probs_all, preds_all = predict_points(X, mean, std, W1, b1, W2, b2)
    acc = np.mean(preds_all == y) * 100.0
    print(f"Precisión en 300 puntos (150 América / 150 Europa-Asia-África): {acc:.2f}%")

    test_gps = [
        [19.4326, -99.1332],   # CDMX (América)
        [37.7600, -122.4000],  # San Francisco (América)
        [48.8566, 2.3522],     # París (Europa)
        [35.6762, 139.6503],   # Tokio (Asia)
        [-26.2041, 28.0473],   # Johannesburgo (África)
    ]
    names = ["CDMX", "San Francisco", "París", "Tokio", "Johannesburgo"]
    test_probs, test_preds = predict_points(test_gps, mean, std, W1, b1, W2, b2)

    print("\n--- Predicciones de prueba ---")
    for name, coord, p, pred in zip(names, test_gps, test_probs, test_preds):
        clase = "América (0)" if pred[0] == 0 else "Europa/Asia/África (1)"
        print(f"{name:14s} {coord} -> {clase:22s} (prob clase 1: {p[0]:.3f})")


if __name__ == "__main__":
    main()
