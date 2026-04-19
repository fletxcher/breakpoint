import torch
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from architecture import BreakPoint

st.set_page_config(page_title="BreakPoint", layout="wide")
st.title("BreakPoint: Stress-Strain Curve Predictor")
st.caption("Physics-Informed Neural Network For Additively Manufactured 3D Models")


@st.cache_resource
def load_model():
    return BreakPoint.load("models/breakpoint_best.pt")


model = load_model()

st.subheader("Print Configuration")
c1, c2, c3 = st.columns(3)
infill = c1.slider("Infill density", 0.0, 1.0, 0.2, step=0.05, format="%.2f")
layer_height = c2.slider(
    "Layer height (mm)", 0.08, 0.30, 0.20, step=0.01, format="%.2f"
)
nozzle_temp = c3.slider("Nozzle temp (°C)", 180, 260, 200, step=5)

c5, c6, _ = st.columns(3)
max_strain = c5.slider(
    label="Max Strain (mm/mm)",
    min_value=0.05,
    max_value=0.30,
    value=0.15,
    step=0.01,
    format="%.2f",
)
print_speed = c6.slider("Print speed (mm/s)", 20, 100, 50, step=5)
n_points = 1000

st.divider()

# extract the printing configuration and convert it into input for the model
config = torch.tensor([infill, layer_height, float(nozzle_temp), float(print_speed)])
# predict the stress / strain curve
strains, stresses = model.predict_curve(config, max_strain, n_points)
strains_np = strains.numpy()
stresses_np = stresses.numpy()

# compute numerical dσ/dε
dstress_dstrain = np.gradient(stresses_np, strains_np)

# find where the slope drops below 80% of the inital slope
youngs_modulus = dstress_dstrain[0]
threshold = 0.8 * youngs_modulus

elastic_end_idx = np.where(dstress_dstrain < threshold)[0][0]
elastic_end_strain = strains_np[elastic_end_idx].tolist()
elastic_end_stress = stresses_np[elastic_end_idx].tolist()

# find the peak stress
peak_idx = stresses_np.argmax()
peak_stress = stresses_np[peak_idx]
peak_strain = strains_np[peak_idx]
stress_1pct = stresses_np[abs(strains_np - 0.01).argmin()]

col1, col2 = st.columns(2)
col1.metric("Peak Stress", f"{peak_stress:.2f} MPa", border=True)
col1.metric("Young's Modulus", f"{(youngs_modulus * 1e-6):.8f} MPa", border=True)
col2.metric("Strain @ Peak", f"{peak_strain:.4f} mm/mm", border=True)
col2.metric("Stress @ 1% Strain", f"{stress_1pct:.2f} MPa", border=True)

fig = go.Figure()

# draw the stress / strain curve
fig.add_trace(
    go.Scatter(
        x=strains_np,
        y=stresses_np,
        mode="lines",
        line=dict(color="#2563eb", width=2),
        name="Predicted Curve",
        hovertemplate="ε = %{x:.4f}<br>σ = %{y:.2f} MPa<extra></extra>",
    )
)

# draw a line that signifies the elastic region
fig.add_vline(
    x=float(elastic_end_strain),
    line=dict(color="#4bdc1a", dash="dash", width=1),
    annotation_text=f"Elastic Region",
    annotation_position="top right",
)

# draw a line that signifies the ultimate tensile strength
fig.add_vline(
    x=float(peak_strain),
    line=dict(color="#dc2626", dash="dash", width=1),
    annotation_text=f"Peak: {peak_stress:.1f} MPa",
    annotation_position="top right",
)

fig.update_layout(
    xaxis_title="Strain (mm/mm)",
    yaxis_title="Stress (MPa)",
    xaxis=dict(showgrid=True, zeroline=True, zerolinecolor="Black", rangemode="tozero"),
    yaxis=dict(showgrid=True, zeroline=True, zerolinecolor="Black", rangemode="tozero"),
    title="Predicted Curve",
    title_font_size=32,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)

st.plotly_chart(fig, use_container_width=True, height=800)
