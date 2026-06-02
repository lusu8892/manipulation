import numpy as np
from scipy.optimize import Bounds, minimize
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# f(v1, v2) = a11*v1^2 + a12*v1*v2 + a22*v2^2 + b1*v1 + b2*v2 + c
a11 = 0.691803
a12 = -0.792079
a22 = 0.276676
b1 = 0.050819
b2 = -0.252178
c = 0.250000

def f(v1, v2):
    return a11*v1**2 + a12*v1*v2 + a22*v2**2 + b1*v1 + b2*v2 + c

# Box constraints
lo, hi = -2.0, 2.0

# Unconstrained stationary point from grad f = 0
# [2a11  a12 ] [v1] + [b1] = 0
# [ a12 2a22] [v2]   [b2]
A = np.array([[2*a11, a12],
              [a12, 2*a22]], dtype=float)
b = np.array([b1, b2], dtype=float)
v_unc = -np.linalg.solve(A, b)

# Constrained minimizer over the box [lo, hi]^2 using a library optimizer.
def f_vec(v):
    return f(v[0], v[1])

res = minimize(
    f_vec,
    x0=np.zeros(2, dtype=float),
    method="L-BFGS-B",
    bounds=Bounds([lo, lo], [hi, hi]),
)
v_star = res.x
f_star = float(res.fun)

print("Unconstrained stationary point:", v_unc)
print("Constrained minimizer over box:", v_star)
print("Minimum value f(v*) =", f_star)

# Grid for plotting
n = 150
v1 = np.linspace(lo, hi, n)
v2 = np.linspace(lo, hi, n)
V1, V2 = np.meshgrid(v1, v2)
F = f(V1, V2)

fig = make_subplots(
    rows=1,
    cols=3,
    specs=[[{"type": "xy"}, {"type": "scene"}, {"type": "scene"}]],
    subplot_titles=(
        "Contour in [-2, 2]^2",
        "Surface in [-10, 10]^2",
        "Surface in [-2, 2]^2",
    ),
)

# Contour in [-2, 2]^2
fig.add_trace(
    go.Contour(
        x=v1,
        y=v2,
        z=F,
        colorscale="Viridis",
        contours=dict(showlines=True),
        colorbar=dict(title="f(v1, v2)", x=0.30),
        name="f contour",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=[lo, hi, hi, lo, lo],
        y=[lo, lo, hi, hi, lo],
        mode="lines",
        line=dict(color="red", dash="dash", width=2),
        name="constraints [-2,2]^2",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=[v_star[0]],
        y=[v_star[1]],
        mode="markers",
        marker=dict(color="red", size=10),
        name=f"constrained min: f={f_star:.6f}",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=[v_unc[0]],
        y=[v_unc[1]],
        mode="markers",
        marker=dict(color="white", size=10, symbol="x"),
        name="unconstrained stationary",
    ),
    row=1,
    col=1,
)

# Wider 3D surface plot (same minimizer from [-2, 2]^2 shown on a bigger domain)
lo_wide, hi_wide = -10.0, 10.0
v1_wide = np.linspace(lo_wide, hi_wide, n)
v2_wide = np.linspace(lo_wide, hi_wide, n)
V1_wide, V2_wide = np.meshgrid(v1_wide, v2_wide)
F_wide = f(V1_wide, V2_wide)

fig.add_trace(
    go.Surface(
        x=V1_wide,
        y=V2_wide,
        z=F_wide,
        colorscale="Viridis",
        showscale=True,
        colorbar=dict(title="f(v1, v2)", x=0.67),
        opacity=0.95,
        name="wide surface",
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter3d(
        x=[v_star[0]],
        y=[v_star[1]],
        z=[f_star],
        mode="markers",
        marker=dict(color="red", size=5),
        name=f"constrained min: f={f_star:.6f}",
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter3d(
        x=[v_unc[0]],
        y=[v_unc[1]],
        z=[f(v_unc[0], v_unc[1])],
        mode="markers",
        marker=dict(color="white", size=5, symbol="x"),
        name="unconstrained stationary",
    ),
    row=1,
    col=2,
)
# Guide line parallel to x-axis at y = 2.
x_line = np.linspace(lo_wide, hi_wide, n)
y_line = np.full_like(x_line, 2.0)
z_line = f(x_line, y_line)
fig.add_trace(
    go.Scatter3d(
        x=x_line,
        y=y_line,
        z=z_line,
        mode="lines",
        line=dict(color="cyan", width=6),
        name="y = 2",
    ),
    row=1,
    col=2,
)

# Guide line parallel to y-axis at x = optimal x from constrained solution.
y_line_opt = np.linspace(lo_wide, hi_wide, n)
x_line_opt = np.full_like(y_line_opt, v_star[0])
z_line_opt = f(x_line_opt, y_line_opt)
fig.add_trace(
    go.Scatter3d(
        x=x_line_opt,
        y=y_line_opt,
        z=z_line_opt,
        mode="lines",
        line=dict(color="magenta", width=6),
        name="x = optimal x",
    ),
    row=1,
    col=2,
)

# 3D surface in [-2, 2]^2
fig.add_trace(
    go.Surface(
        x=V1,
        y=V2,
        z=F,
        colorscale="Viridis",
        showscale=True,
        colorbar=dict(title="f(v1, v2)", x=1.01),
        opacity=0.95,
        name="local surface",
    ),
    row=1,
    col=3,
)
fig.add_trace(
    go.Scatter3d(
        x=[v_star[0]],
        y=[v_star[1]],
        z=[f_star],
        mode="markers",
        marker=dict(color="red", size=5),
        showlegend=False,
        name="constrained min",
    ),
    row=1,
    col=3,
)
fig.add_trace(
    go.Scatter3d(
        x=[v_unc[0]],
        y=[v_unc[1]],
        z=[f(v_unc[0], v_unc[1])],
        mode="markers",
        marker=dict(color="white", size=5, symbol="x"),
        showlegend=False,
        name="unconstrained stationary",
    ),
    row=1,
    col=3,
)

fig.update_layout(
    height=650,
    width=1800,
    template="plotly_dark",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
fig.update_xaxes(title_text="v1", row=1, col=1)
fig.update_yaxes(title_text="v2", row=1, col=1, scaleanchor="x", scaleratio=1)
fig.update_scenes(xaxis_title="v1", yaxis_title="v2", zaxis_title="f", row=1, col=2)
fig.update_scenes(xaxis_title="v1", yaxis_title="v2", zaxis_title="f", row=1, col=3)

output_html = "pick/plot_function.html"
fig.write_html(output_html, include_plotlyjs="cdn")
print(f"Saved interactive plot to: {output_html}")
