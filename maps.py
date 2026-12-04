import numpy as np
import pandas as pd
import streamlit as st

from train_maps_nn import CITIES, generate_gps_datasets, predict_points, train_numpy_mlp

st.set_page_config(page_title="Challenge Maps — CDMX vs Brisbane", layout="wide")

st.title("Challenge Maps — Clasificador GPS con Red Neuronal en NumPy")
st.subheader("CDMX (América — Clase 0) vs Brisbane (Australia — Clase 1)")

with st.sidebar:
	st.header("Parámetros de entrenamiento")
	n_per_class = st.slider("Puntos por ciudad", min_value=50, max_value=300, value=150, step=10)
	spread_deg = st.slider("Dispersión geográfica (°)", min_value=0.5, max_value=5.0, value=2.5, step=0.5)
	epochs = st.slider("Épocas", min_value=200, max_value=3000, value=1500, step=100)
	lr = st.select_slider("Learning rate", options=[0.005, 0.01, 0.05, 0.1], value=0.05)

X, X_norm, y, mean, std = generate_gps_datasets(n_per_class=n_per_class, spread_deg=spread_deg, seed=42)
W1, b1, W2, b2 = train_numpy_mlp(X_norm, y, hidden_units=12, lr=lr, epochs=epochs, seed=42)

df_map = pd.DataFrame({
	"lat": X[:, 0],
	"lon": X[:, 1],
	"ciudad": np.where(y.flatten() == 0, "CDMX (América)", "Brisbane (Australia)"),
})

col_map, col_info = st.columns([2, 1])

with col_map:
	st.map(df_map, latitude="lat", longitude="lon")

with col_info:
	st.markdown("### Ciudades base")
	st.write(f"**CDMX (0):** `{CITIES['CDMX']['coord'][0]}, {CITIES['CDMX']['coord'][1]}`")
	st.write(f"**Brisbane (1):** `{CITIES['Brisbane']['coord'][0]}, {CITIES['Brisbane']['coord'][1]}`")
	_, preds_all = predict_points(X, mean, std, W1, b1, W2, b2)
	train_acc = float(np.mean(preds_all == y) * 100.0)
	st.metric("Exactitud en dataset (300 pts)", f"{train_acc:.2f}%")

st.divider()
st.subheader("Probar coordenada personalizada o ciudad base")

preset = st.selectbox("Atajo de ciudad", ["Personalizada", "CDMX", "Brisbane"], index=2)
if preset == "CDMX":
	default_lat, default_lon = CITIES["CDMX"]["coord"]
elif preset == "Brisbane":
	default_lat, default_lon = CITIES["Brisbane"]["coord"]
else:
	default_lat, default_lon = 0.0, 0.0

c1, c2 = st.columns(2)
with c1:
	test_lat = st.number_input("Latitud", value=float(default_lat), format="%.4f")
with c2:
	test_lon = st.number_input("Longitud", value=float(default_lon), format="%.4f")

prob_pt, pred_pt = predict_points([[test_lat, test_lon]], mean, std, W1, b1, W2, b2)
prob_brisbane = float(prob_pt[0, 0]) * 100.0
prob_cdmx = (1.0 - float(prob_pt[0, 0])) * 100.0

ganadora = "CDMX — América (0)" if pred_pt[0, 0] == 0 else "Brisbane — Australia (1)"
st.info(f"Punto `({test_lat:.4f}, {test_lon:.4f})` → Clasificación final: **{ganadora}**")

m1, m2 = st.columns(2)
with m1:
	st.metric("Exactitud / Probabilidad CDMX (Clase 0)", f"{prob_cdmx:.2f}%")
	st.progress(min(max(int(round(prob_cdmx)), 0), 100))
with m2:
	st.metric("Exactitud / Probabilidad Brisbane (Clase 1)", f"{prob_brisbane:.2f}%")
	st.progress(min(max(int(round(prob_brisbane)), 0), 100))

st.divider()
st.subheader("Validación con 20 puntos GPS (10 CDMX / 10 Brisbane)")

rng_val = np.random.default_rng(123)
val_cdmx = np.column_stack([
	rng_val.normal(CITIES["CDMX"]["coord"][0], spread_deg, 10),
	rng_val.normal(CITIES["CDMX"]["coord"][1], spread_deg, 10),
])
val_brisbane = np.column_stack([
	rng_val.normal(CITIES["Brisbane"]["coord"][0], spread_deg, 10),
	rng_val.normal(CITIES["Brisbane"]["coord"][1], spread_deg, 10),
])
X_val = np.vstack([val_cdmx, val_brisbane])
y_val = np.array([0] * 10 + [1] * 10)

val_probs, val_preds = predict_points(X_val, mean, std, W1, b1, W2, b2)
val_acc = float(np.mean(val_preds.flatten() == y_val) * 100.0)
st.write(f"Precisión en validación (20 puntos): **{val_acc:.1f}%**")

df_val = pd.DataFrame({
	"lat": np.round(X_val[:, 0], 4),
	"lon": np.round(X_val[:, 1], 4),
	"real": y_val,
	"predicho": val_preds.flatten(),
	"exactitud_CDMX_%": np.round((1.0 - val_probs.flatten()) * 100.0, 2),
	"exactitud_Brisbane_%": np.round(val_probs.flatten() * 100.0, 2),
	"acierto": val_preds.flatten() == y_val,
})
st.dataframe(df_val, use_container_width=True)
