import numpy as np
import pandas as pd

from train_maps_nn import CITIES, sigmoid


def build_20_points_excel(seed: int = 123):
    rng = np.random.default_rng(seed)

    # 10 puntos CDMX (clase 0) y 10 puntos Brisbane (clase 1)
    cdmx = np.column_stack([
        rng.normal(CITIES["CDMX"]["coord"][0], 2.5, 10),
        rng.normal(CITIES["CDMX"]["coord"][1], 2.5, 10),
    ])
    brisbane = np.column_stack([
        rng.normal(CITIES["Brisbane"]["coord"][0], 2.5, 10),
        rng.normal(CITIES["Brisbane"]["coord"][1], 2.5, 10),
    ])

    pts = np.vstack([cdmx, brisbane])
    y_true = np.array([0] * 10 + [1] * 10, dtype=float)
    ciudad = ["CDMX"] * 10 + ["Brisbane"] * 10

    # Normalización simple para que las 2 épocas converjan claro en la tabla
    lat_norm = (pts[:, 0] - pts[:, 0].mean()) / pts[:, 0].std()
    lon_norm = (pts[:, 1] - pts[:, 1].mean()) / pts[:, 1].std()

    # Pesos iniciales (neurona simple estilo hoja de cálculo)
    w_lat, w_lon, b = 0.10, 0.10, 0.00
    lr = 0.50

    rows = []
    for epoch in [1, 2]:
        for i in range(20):
            x1 = lat_norm[i]
            x2 = lon_norm[i]
            target = y_true[i]

            z = w_lat * x1 + w_lon * x2 + b
            y_hat = float(sigmoid(z))
            error = target - y_hat

            # Gradiente sigmoide + actualización
            delta = error * y_hat * (1.0 - y_hat)
            w_lat_new = w_lat + lr * delta * x1
            w_lon_new = w_lon + lr * delta * x2
            b_new = b + lr * delta

            rows.append({
                "Epoca": epoch,
                "Punto": i + 1,
                "Ciudad_Real": ciudad[i],
                "Latitud": round(pts[i, 0], 4),
                "Longitud": round(pts[i, 1], 4),
                "y_real": int(target),
                "w_lat": round(w_lat, 4),
                "w_lon": round(w_lon, 4),
                "bias": round(b, 4),
                "z": round(z, 4),
                "y_pred_sigmoide": round(y_hat, 4),
                "error": round(error, 4),
                "pred_clase": 1 if y_hat >= 0.5 else 0,
            })

            w_lat, w_lon, b = w_lat_new, w_lon_new, b_new

    df = pd.DataFrame(rows)
    df.to_csv("validacion_20_puntos_2_epocas.csv", index=False)
    print(df.to_string(index=False))
    print("\nArchivo generado: validacion_20_puntos_2_epocas.csv")


if __name__ == "__main__":
    build_20_points_excel()
