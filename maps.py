import numpy as np
import pandas as pd
import streamlit as st

from train_maps_nn import CITIES, generate_gps_datasets, predict_points, train_numpy_mlp


#st.set_page_config(page_title=Challenge Maps — CDMX vs Tokio, layout="wide")
#st.title(Challenge Maps — CDMX (América) vs Tokio))

#st.caption(Red neuronal desde cero en NumPy + mapa con Streamlit)












st.set_page_config(page_title="Challenge Maps — CDMX vs Brisbane", layout="wide")
st.title("Challenge Maps — CDMX (América) vs Brisbane (Australia)")

st.caption("Red neuronal desde cero en NumPy + mapa con Streamlit")



X, X_norm, y, mean, std = generate_gps_datasets(n_per_class=150, spread_deg=2.5, seed=42)
W1, b1, W2, b2 = train_numpy_mlp(X_norm, y, hidden_units=12, lr=0.05, epochs=1500, seed=42)

st.subheader("Probar coordenada personalizada o ciudad base")
ciudad_sel = st.selectbox("Atajo de ciudad", ["Personalizada", "CDMX", "Brisbane"])

default_lat, default_lon = 19.4326, -99.1332
if ciudad_sel in CITIES:
    default_lat, default_lon = CITIES[ciudad_sel]["coord"]

col1, col2 = st.columns(2)
with col1:
    lat_in = st.number_input("Latitud", min_value=-90.0, max_value=90.0, value=float(default_lat), step=0.1)
with col2:
    lon_in = st.number_input("Longitud", min_value=-180.0, max_value=180.0, value=float(default_lon), step=0.1)

prob_pt, pred_pt = predict_points([[lat_in, lon_in]], mean, std, W1, b1, W2, b2)
grupo_pt = "CDMX — América (0)" if pred_pt[0, 0] == 0 else "Brisbane — Australia (1)"
st.info(f"Punto ({lat_in:.4f}, {lon_in:.4f}) -> **{grupo_pt}** | Probabilidad clase 1: `{prob_pt[0, 0]:.3f}`")



st.subheader("Validación con 20 puntos GPS (10 CDMX / 10 Brisbane)")
rng_val = np.random.default_rng(123)
val_cdmx = np.column_stack([
    rng_val.normal(CITIES["CDMX"]["coord"][0], 2.5, 10),
    rng_val.normal(CITIES["CDMX"]["coord"][1], 2.5, 10),
])
val_brisbane = np.column_stack([
    rng_val.normal(CITIES["Brisbane"]["coord"][0], 2.5, 10),
    rng_val.normal(CITIES["Brisbane"]["coord"][1], 2.5, 10),




])
val_pts = np.vstack([val_cdmx, val_brisbane])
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


st.subheader("Mapa de puntos generados (150 CDMX + 150 Brisbane)")


df_map = pd.DataFrame(X, columns=["lat", "lon"])
st.map(df_map)
