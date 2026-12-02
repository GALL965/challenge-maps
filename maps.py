import numpy as np
import pandas as pd
import streamlit as st

from train_maps_nn import generate_gps_datasets, predict_points, train_numpy_mlp

st.set_page_config(page_title="Challenge Maps", layout="wide")
st.title("Challenge Maps — Clasificador GPS en NumPy")
st.caption("Red neuronal desde cero en NumPy + mapa con Streamlit")

X, X_norm, y, mean, std = generate_gps_datasets(n_per_class=150, seed=42)
W1, b1, W2, b2 = train_numpy_mlp(X_norm, y, hidden_units=12, lr=0.05, epochs=1500, seed=42)

# Probar un punto personalizado
st.subheader("Probar coordenada personalizada")
col1, col2 = st.columns(2)
with col1:
    lat_in = st.number_input("Latitud", min_value=-90.0, max_value=90.0, value=19.4326, step=0.1)
with col2:
    lon_in = st.number_input("Longitud", min_value=-180.0, max_value=180.0, value=-99.1332, step=0.1)

prob_pt, pred_pt = predict_points([[lat_in, lon_in]], mean, std, W1, b1, W2, b2)
grupo_pt = "América (0)" if pred_pt[0, 0] == 0 else "Europa/Asia/África (1)"
st.info(f"Punto ({lat_in}, {lon_in}) -> **{grupo_pt}** | Probabilidad clase 1: `{prob_pt[0, 0]:.3f}`")

# Validación con 20 puntos GPS
st.subheader("Validación con 20 puntos GPS")
rng_val = np.random.default_rng(123)
val_pts = np.vstack([
    np.column_stack([rng_val.uniform(-30, 50, 10), rng_val.uniform(-120, -50, 10)]),
    np.column_stack([rng_val.uniform(-25, 55, 10), rng_val.uniform(-10, 120, 10)]),
])
val_real = np.array([0] * 10 + [1] * 10)
val_probs, val_preds = predict_points(val_pts, mean, std, W1, b1, W2, b2)

df_val = pd.DataFrame({
    "lat": np.round(val_pts[:, 0], 4),
    "lon": np.round(val_pts[:, 1], 4),
    "real": val_real,
    "predicho": val_preds[:, 0],
    "prob_clase_1": np.round(val_probs[:, 0], 3),
})
df_val["acierto"] = df_val["real"] == df_val["predicho"]
st.write(f"Precisión en validación (20 puntos): **{df_val['acierto'].mean() * 100:.1f}%**")
st.dataframe(df_val, use_container_width=True)

# Mapa general de los 300 puntos
st.subheader("Mapa de puntos generados (300 puntos)")
df_map = pd.DataFrame(X, columns=["lat", "lon"])
st.map(df_map)
