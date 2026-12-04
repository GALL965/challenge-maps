import numpy as np

# CITIES = {
#     "CDMX": {"coord": [19.4326, -99.1332], "label": 0, "region": "América"},
#     "tokyo": {"coord": [], "label": 1, "region": "Asia"},
# }

CITIES = {
    "CDMX": {"coord": [19.4326, -99.1332], "label": 0, "region": "América"},
    "Brisbane": {"coord": [-27.4698, 153.0251], "label": 1, "region": "Australia"},
}


def sigmoid(z):
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def generate_gps_datasets(n_per_class: int = 150, spread_deg: float = 2.5, seed: int = 42):
    rng = np.random.default_rng(seed)

    cdmx_center = CITIES["CDMX"]["coord"]
    brisbane_center = CITIES["Brisbane"]["coord"]

    # Clase 0: 150 puntos alrededor de CDMX (América)
    cdmx_pts = np.column_stack([
        rng.normal(cdmx_center[0], spread_deg, size=n_per_class),
        rng.normal(cdmx_center[1], spread_deg, size=n_per_class),
    ])

    # Clase 1: 150 puntos alrededor de Brisbane (Australia)
    brisbane_pts = np.column_stack([
        rng.normal(brisbane_center[0], spread_deg, size=n_per_class),
        rng.normal(brisbane_center[1], spread_deg, size=n_per_class),
    ])

    X = np.vstack([cdmx_pts, brisbane_pts]).astype(np.float64)
    y = np.vstack([
        np.zeros((n_per_class, 1)),
        np.ones((n_per_class, 1)),
    ]).astype(np.float64)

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
        z1 = X_norm @ W1 + b1
        a1 = np.tanh(z1)
        z2 = a1 @ W2 + b2
        y_hat = sigmoid(z2)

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
    X, X_norm, y, mean, std = generate_gps_datasets(n_per_class=150, spread_deg=2.5, seed=42)
    W1, b1, W2, b2 = train_numpy_mlp(X_norm, y, hidden_units=12, lr=0.05, epochs=1500, seed=42)

    _, preds_all = predict_points(X, mean, std, W1, b1, W2, b2)
    acc = np.mean(preds_all == y) * 100.0
    print(f"Precisión en 300 puntos (150 CDMX / 150 Brisbane): {acc:.2f}%")

    test_coords = [CITIES["CDMX"]["coord"], CITIES["Brisbane"]["coord"]]
    test_names = ["CDMX", "Brisbane"]
    test_probs, test_preds = predict_points(test_coords, mean, std, W1, b1, W2, b2)

    print("\n--- Predicciones de prueba ---")
    for name, coord, p, pred in zip(test_names, test_coords, test_probs, test_preds):
        clase = "CDMX - América (0)" if pred[0] == 0 else "Brisbane - Australia (1)"
        pct_brisbane = p[0] * 100.0
        pct_cdmx = (1.0 - p[0]) * 100.0
        print(
            f"{name:10s} {coord} -> {clase:25s} | "
            f"CDMX: {pct_cdmx:6.2f}% | Brisbane: {pct_brisbane:6.2f}%"
        )


if __name__ == "__main__":
    main()
