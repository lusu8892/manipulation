from __future__ import annotations

import json
import math
import tempfile
import webbrowser
from pathlib import Path

import numpy as np


LINK_LENGTH = 1.0
LINEAR_ALGEBRA_TOLERANCE = 1e-8


def forward_kinematics_general(q: np.ndarray) -> np.ndarray:
    angles = np.cumsum(q)
    link_vectors = LINK_LENGTH * np.column_stack((np.cos(angles), np.sin(angles)))
    return np.cumsum(link_vectors, axis=0)


def jacobian_general(q: np.ndarray) -> np.ndarray:
    angles = np.cumsum(q)
    sines = np.sin(angles)
    cosines = np.cos(angles)
    jacobian_matrix = np.zeros((2, len(q)))
    for joint_index in range(len(q)):
        jacobian_matrix[0, joint_index] = -LINK_LENGTH * np.sum(sines[joint_index:])
        jacobian_matrix[1, joint_index] = LINK_LENGTH * np.sum(cosines[joint_index:])
    return jacobian_matrix


def solve_joint_velocity(
    jacobian_matrix: np.ndarray,
    desired_velocity: np.ndarray,
    *,
    tolerance: float = LINEAR_ALGEBRA_TOLERANCE,
) -> tuple[bool, np.ndarray, np.ndarray, float, int]:
    joint_velocity, *_ = np.linalg.lstsq(
        jacobian_matrix,
        desired_velocity,
        rcond=None,
    )
    achieved_velocity = jacobian_matrix @ joint_velocity
    residual = float(np.linalg.norm(desired_velocity - achieved_velocity))
    rank = int(np.linalg.matrix_rank(jacobian_matrix, tol=tolerance))
    is_reachable = residual <= tolerance * max(1.0, np.linalg.norm(desired_velocity))
    return is_reachable, joint_velocity, achieved_velocity, residual, rank


def nullspace_basis(
    jacobian_matrix: np.ndarray,
    *,
    tolerance: float = LINEAR_ALGEBRA_TOLERANCE,
) -> np.ndarray:
    _, singular_values, right_singular_vectors_transposed = np.linalg.svd(
        jacobian_matrix,
        full_matrices=True,
    )
    rank = int(np.sum(singular_values > tolerance))
    return right_singular_vectors_transposed[rank:]


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    return (angles + np.pi) % (2 * np.pi) - np.pi


def html_for_planar_arm_app(
    *,
    num_links: int,
    initial_q: list[float],
    title: str,
) -> str:
    workspace_radius = num_links * LINK_LENGTH
    plot_limit = workspace_radius + 0.2
    circle = [
        [workspace_radius * math.cos(theta), workspace_radius * math.sin(theta)]
        for theta in np.linspace(0, 2 * math.pi, 181)
    ]
    config = {
        "numLinks": num_links,
        "initialQ": initial_q,
        "title": title,
        "workspaceRadius": workspace_radius,
        "plotLimit": plot_limit,
        "circle": circle,
        "snapDistance": 0.15,
    }
    config_json = json.dumps(config)
    qdot_panel = (
        '<div id="qdot" class="plot"></div>'
        if num_links == 3
        else ""
    )
    grid_columns = "1fr 1fr 1fr" if num_links == 3 else "1fr 1fr"
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 16px; }}
    .plots {{ display: grid; grid-template-columns: {grid_columns}; gap: 18px; }}
    .plot {{ min-height: 650px; }}
    .controls {{ margin-top: 14px; max-width: 1100px; }}
    .control-row {{ display: grid; grid-template-columns: 70px 1fr 110px; gap: 10px; align-items: center; margin: 8px 0; }}
    input[type="number"] {{ width: 100px; }}
    pre {{ white-space: pre-wrap; background: #f7f7f7; padding: 10px; border: 1px solid #ccc; border-radius: 6px; }}
  </style>
</head>
<body>
  <h2>{title}</h2>
  <div class="plots">
    <div id="arm" class="plot"></div>
    <div id="jacobian" class="plot"></div>
    {qdot_panel}
  </div>
  <div class="controls" id="controls"></div>
  <pre id="status"></pre>
<script>
const CFG = {config_json};
const EPS = 1e-8;
let q = CFG.initialQ.slice();
let target = null;
let desiredVelocity = null;
let desiredVelocitySnapped = false;

function wrapToPi(value) {{
  return ((value + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
}}

function norm2(vector) {{
  return Math.hypot(...vector);
}}

function dot(a, b) {{
  return a.reduce((sum, value, index) => sum + value * b[index], 0);
}}

function cumulativeAngles(qValue) {{
  const angles = [];
  let total = 0;
  for (const value of qValue) {{
    total += value;
    angles.push(total);
  }}
  return angles;
}}

function forwardKinematics(qValue) {{
  const angles = cumulativeAngles(qValue);
  const points = [];
  let x = 0;
  let y = 0;
  for (const angle of angles) {{
    x += Math.cos(angle);
    y += Math.sin(angle);
    points.push([x, y]);
  }}
  return points;
}}

function jacobian(qValue) {{
  const angles = cumulativeAngles(qValue);
  const J = [new Array(CFG.numLinks).fill(0), new Array(CFG.numLinks).fill(0)];
  for (let joint = 0; joint < CFG.numLinks; joint++) {{
    for (let link = joint; link < CFG.numLinks; link++) {{
      J[0][joint] += -Math.sin(angles[link]);
      J[1][joint] += Math.cos(angles[link]);
    }}
  }}
  return J;
}}

function matrixRank2xN(J) {{
  const norm = Math.sqrt([...J[0], ...J[1]].reduce((sum, value) => sum + value * value, 0));
  if (norm < EPS) return 0;
  for (let i = 0; i < CFG.numLinks; i++) {{
    for (let j = i + 1; j < CFG.numLinks; j++) {{
      const det = J[0][i] * J[1][j] - J[0][j] * J[1][i];
      if (Math.abs(det) > EPS) return 2;
    }}
  }}
  return 1;
}}

function columnSpaceDirection(J) {{
  for (let i = 0; i < CFG.numLinks; i++) {{
    const column = [J[0][i], J[1][i]];
    const length = norm2(column);
    if (length > EPS) return [column[0] / length, column[1] / length];
  }}
  return null;
}}

function projectToColumnSpace(J, v) {{
  const rank = matrixRank2xN(J);
  if (rank === 2) return {{ projected: v.slice(), distance: 0, rank }};
  if (rank === 0) return {{ projected: [0, 0], distance: norm2(v), rank }};
  const direction = columnSpaceDirection(J);
  const magnitude = dot(direction, v);
  const projected = [magnitude * direction[0], magnitude * direction[1]];
  return {{ projected, distance: norm2([v[0] - projected[0], v[1] - projected[1]]), rank }};
}}

function pseudoInverse2x2Symmetric(a, b, c) {{
  const trace = a + c;
  const delta = Math.hypot(a - c, 2 * b);
  const lambda1 = 0.5 * (trace + delta);
  const lambda2 = 0.5 * (trace - delta);
  function projector(lambda) {{
    if (Math.abs(b) > EPS || Math.abs(lambda - a) > EPS) {{
      const vector = [b, lambda - a];
      const length = norm2(vector);
      return [vector[0] / length, vector[1] / length];
    }}
    return lambda >= a ? [1, 0] : [0, 1];
  }}
  let Aplus = [[0, 0], [0, 0]];
  for (const lambda of [lambda1, lambda2]) {{
    if (Math.abs(lambda) < EPS) continue;
    const u = projector(lambda);
    Aplus[0][0] += (u[0] * u[0]) / lambda;
    Aplus[0][1] += (u[0] * u[1]) / lambda;
    Aplus[1][0] += (u[1] * u[0]) / lambda;
    Aplus[1][1] += (u[1] * u[1]) / lambda;
  }}
  return Aplus;
}}

function solveJointVelocity(J, v) {{
  const a = dot(J[0], J[0]);
  const b = dot(J[0], J[1]);
  const c = dot(J[1], J[1]);
  const Aplus = pseudoInverse2x2Symmetric(a, b, c);
  const y = [
    Aplus[0][0] * v[0] + Aplus[0][1] * v[1],
    Aplus[1][0] * v[0] + Aplus[1][1] * v[1],
  ];
  const qdot = [];
  for (let i = 0; i < CFG.numLinks; i++) {{
    qdot.push(J[0][i] * y[0] + J[1][i] * y[1]);
  }}
  const achieved = [
    dot(J[0], qdot),
    dot(J[1], qdot),
  ];
  const residual = norm2([v[0] - achieved[0], v[1] - achieved[1]]);
  const rank = matrixRank2xN(J);
  return {{ reachable: residual <= EPS * Math.max(1, norm2(v)), qdot, achieved, residual, rank }};
}}

function cross(a, b) {{
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}}

function normalize(vector) {{
  const length = norm2(vector);
  return length > EPS ? vector.map(value => value / length) : vector.slice();
}}

function nullspaceBasis(J) {{
  if (CFG.numLinks !== 3) return [];
  const row0 = J[0].slice();
  const row1 = J[1].slice();
  const rank = matrixRank2xN(J);
  if (rank === 2) return [normalize(cross(row0, row1))];
  const row = norm2(row0) > EPS ? normalize(row0) : normalize(row1);
  if (norm2(row) < EPS) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const seed = Math.abs(row[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const basis0 = normalize(cross(row, seed));
  const basis1 = normalize(cross(row, basis0));
  return [basis0, basis1];
}}

function inverseKinematics(targetPoint, initialQ) {{
  if (norm2(targetPoint) > CFG.workspaceRadius + 1e-4) {{
    const tcp = forwardKinematics(initialQ).at(-1);
    return {{ success: false, q: initialQ, iterations: 0, error: norm2([targetPoint[0] - tcp[0], targetPoint[1] - tcp[1]]) }};
  }}
  let qCandidate = initialQ.slice();
  for (let iteration = 1; iteration <= 300; iteration++) {{
    const tcp = forwardKinematics(qCandidate).at(-1);
    const error = [targetPoint[0] - tcp[0], targetPoint[1] - tcp[1]];
    const errorNorm = norm2(error);
    if (errorNorm < 1e-4) return {{ success: true, q: qCandidate.map(wrapToPi), iterations: iteration, error: errorNorm }};
    const J = jacobian(qCandidate);
    const solution = solveJointVelocity(J, error);
    let deltaQ = solution.qdot;
    const stepNorm = norm2(deltaQ);
    if (stepNorm > 0.2) deltaQ = deltaQ.map(value => value * 0.2 / stepNorm);
    qCandidate = qCandidate.map((value, index) => wrapToPi(value + deltaQ[index]));
  }}
  const tcp = forwardKinematics(qCandidate).at(-1);
  return {{ success: false, q: qCandidate.map(wrapToPi), iterations: 300, error: norm2([targetPoint[0] - tcp[0], targetPoint[1] - tcp[1]]) }};
}}

function matrixString(J) {{
  return J.map(row => "[" + row.map(value => value.toFixed(4).padStart(8)).join(" ") + "]").join("\\n");
}}

function buildControls() {{
  const controls = document.getElementById("controls");
  for (let i = 0; i < CFG.numLinks; i++) {{
    const row = document.createElement("div");
    row.className = "control-row";
    row.innerHTML = `
      <label>q${{i}} [rad]</label>
      <input id="slider-${{i}}" type="range" min="${{-Math.PI}}" max="${{Math.PI}}" step="0.001" value="${{q[i]}}">
      <input id="input-${{i}}" type="number" step="0.0001" value="${{q[i].toFixed(4)}}">`;
    controls.appendChild(row);
    row.querySelector(`#slider-${{i}}`).addEventListener("input", event => {{
      q[i] = Number(event.target.value);
      document.getElementById(`input-${{i}}`).value = q[i].toFixed(4);
      render();
    }});
    row.querySelector(`#input-${{i}}`).addEventListener("change", event => {{
      q[i] = wrapToPi(Number(event.target.value));
      document.getElementById(`slider-${{i}}`).value = q[i];
      event.target.value = q[i].toFixed(4);
      render();
    }});
  }}
}}

function syncControls() {{
  for (let i = 0; i < CFG.numLinks; i++) {{
    document.getElementById(`slider-${{i}}`).value = q[i];
    document.getElementById(`input-${{i}}`).value = q[i].toFixed(4);
  }}
}}

function renderArm(points) {{
  const xs = [0, ...points.map(point => point[0])];
  const ys = [0, ...points.map(point => point[1])];
  const traces = [
    {{ x: CFG.circle.map(point => point[0]), y: CFG.circle.map(point => point[1]), fill: "toself", mode: "lines", name: "reachable workspace", line: {{ color: "rgba(31,119,180,0.55)", dash: "dash" }}, fillcolor: "rgba(31,119,180,0.08)" }},
    {{ x: xs, y: ys, mode: "lines+markers", name: "arm", line: {{ color: "black", width: 4 }}, marker: {{ size: 8 }} }},
    {{ x: [points.at(-1)[0]], y: [points.at(-1)[1]], mode: "markers", name: "TCP", marker: {{ color: "red", size: 12 }} }},
  ];
  if (target) traces.push({{ x: [target[0]], y: [target[1]], mode: "markers", name: "IK target", marker: {{ color: "purple", size: 12, symbol: "x" }} }});
  if (desiredVelocity) traces.push({{ x: [points.at(-1)[0], points.at(-1)[0] + desiredVelocity[0]], y: [points.at(-1)[1], points.at(-1)[1] + desiredVelocity[1]], mode: "lines", name: "desired TCP v", line: {{ color: "green", width: 3 }} }});
  Plotly.react("arm", traces, {{
    title: CFG.title,
    xaxis: {{ range: [-CFG.plotLimit, CFG.plotLimit], scaleanchor: "y", scaleratio: 1 }},
    yaxis: {{ range: [-CFG.plotLimit, CFG.plotLimit] }},
    legend: {{ x: 1.02, y: 1 }},
    margin: {{ l: 45, r: 130, t: 45, b: 45 }},
  }});
}}

function renderJacobian(J) {{
  const traces = [];
  const colors = ["blue", "orange", "brown"];
  for (let i = 0; i < CFG.numLinks; i++) {{
    traces.push({{ x: [0, J[0][i]], y: [0, J[1][i]], mode: "lines+markers", name: `J[:, ${{i}}]`, line: {{ color: colors[i], width: 4 }} }});
  }}
  const rank = matrixRank2xN(J);
  if (rank === 1) {{
    const direction = columnSpaceDirection(J);
    traces.push({{ x: [-CFG.plotLimit * direction[0], CFG.plotLimit * direction[0]], y: [-CFG.plotLimit * direction[1], CFG.plotLimit * direction[1]], mode: "lines", name: "span(J)", line: {{ color: "purple", dash: "dash", width: 3 }} }});
  }}
  if (desiredVelocity) traces.push({{ x: [0, desiredVelocity[0]], y: [0, desiredVelocity[1]], mode: "lines+markers", name: "desired v", line: {{ color: "green", width: 3 }} }});
  Plotly.react("jacobian", traces, {{
    title: "Jacobian / Cartesian Velocity Space",
    xaxis: {{ range: [-CFG.plotLimit, CFG.plotLimit], scaleanchor: "y", scaleratio: 1, zeroline: true }},
    yaxis: {{ range: [-CFG.plotLimit, CFG.plotLimit], zeroline: true }},
    legend: {{ x: 1.02, y: 1 }},
    margin: {{ l: 45, r: 130, t: 45, b: 45 }},
  }});
}}

function renderQdotSpace(J, solution) {{
  if (CFG.numLinks !== 3) return;
  const basis = nullspaceBasis(J);
  const traces = [];
  const t = Array.from({{ length: 80 }}, (_, index) => -2 + 4 * index / 79);
  let axisLimit = 2;
  if (basis.length === 1) {{
    traces.push({{ x: t.map(a => a * basis[0][0]), y: t.map(a => a * basis[0][1]), z: t.map(a => a * basis[0][2]), mode: "lines", name: "null(J)", line: {{ color: "cyan", width: 8 }} }});
  }} else if (basis.length >= 2) {{
    const xs = [], ys = [], zs = [];
    for (let i = 0; i < 15; i++) {{
      xs.push([]); ys.push([]); zs.push([]);
      for (let j = 0; j < 15; j++) {{
        const a = -1.5 + 3 * i / 14;
        const b = -1.5 + 3 * j / 14;
        xs[i].push(a * basis[0][0] + b * basis[1][0]);
        ys[i].push(a * basis[0][1] + b * basis[1][1]);
        zs[i].push(a * basis[0][2] + b * basis[1][2]);
      }}
    }}
    traces.push({{ x: xs, y: ys, z: zs, type: "surface", name: "null(J)", showscale: false, opacity: 0.3, colorscale: [[0, "cyan"], [1, "cyan"]] }});
  }}
  if (solution) {{
    axisLimit = Math.max(axisLimit, Math.max(...solution.qdot.map(Math.abs)) + 1.0);
    if (basis.length === 1) {{
      traces.push({{ x: t.map(a => solution.qdot[0] + a * basis[0][0]), y: t.map(a => solution.qdot[1] + a * basis[0][1]), z: t.map(a => solution.qdot[2] + a * basis[0][2]), mode: "lines", name: "qdot + null(J)", line: {{ color: "green", width: 8 }} }});
    }} else if (basis.length >= 2) {{
      const xs = [], ys = [], zs = [];
      for (let i = 0; i < 15; i++) {{
        xs.push([]); ys.push([]); zs.push([]);
        for (let j = 0; j < 15; j++) {{
          const a = -1.5 + 3 * i / 14;
          const b = -1.5 + 3 * j / 14;
          xs[i].push(solution.qdot[0] + a * basis[0][0] + b * basis[1][0]);
          ys[i].push(solution.qdot[1] + a * basis[0][1] + b * basis[1][1]);
          zs[i].push(solution.qdot[2] + a * basis[0][2] + b * basis[1][2]);
        }}
      }}
      traces.push({{ x: xs, y: ys, z: zs, type: "surface", name: "qdot + null(J)", showscale: false, opacity: 0.3, colorscale: [[0, "green"], [1, "green"]] }});
    }}
    traces.push({{ x: [solution.qdot[0]], y: [solution.qdot[1]], z: [solution.qdot[2]], mode: "markers+text", name: "min-norm qdot", marker: {{ color: "green", size: 7, symbol: "circle" }}, text: ["min-norm"], textposition: "top center" }});
  }}
  traces.push({{ x: [-axisLimit, axisLimit], y: [0, 0], z: [0, 0], mode: "lines", name: "q0dot axis", line: {{ color: "rgba(0,0,0,0.45)", width: 4 }}, showlegend: false }});
  traces.push({{ x: [0, 0], y: [-axisLimit, axisLimit], z: [0, 0], mode: "lines", name: "q1dot axis", line: {{ color: "rgba(0,0,0,0.45)", width: 4 }}, showlegend: false }});
  traces.push({{ x: [0, 0], y: [0, 0], z: [-axisLimit, axisLimit], mode: "lines", name: "q2dot axis", line: {{ color: "rgba(0,0,0,0.45)", width: 4 }}, showlegend: false }});
  traces.push({{ x: [0], y: [0], z: [0], mode: "markers+text", name: "origin", marker: {{ color: "red", size: 10, symbol: "diamond" }}, text: ["origin (0,0,0)"], textposition: "top center" }});
  Plotly.react("qdot", traces, {{
    title: "Joint Velocity Space (qdot)",
    scene: {{
      aspectmode: "cube",
      xaxis: {{ title: "q0dot", range: [-axisLimit, axisLimit], zeroline: true }},
      yaxis: {{ title: "q1dot", range: [-axisLimit, axisLimit], zeroline: true }},
      zaxis: {{ title: "q2dot", range: [-axisLimit, axisLimit], zeroline: true }},
      annotations: [{{ x: 0, y: 0, z: 0, text: "origin", showarrow: true, arrowcolor: "red", font: {{ color: "red" }} }}],
    }},
    legend: {{ x: 0, y: 1 }},
    margin: {{ l: 0, r: 0, t: 45, b: 0 }},
  }});
}}

function render() {{
  const points = forwardKinematics(q);
  const J = jacobian(q);
  const solution = desiredVelocity ? solveJointVelocity(J, desiredVelocity) : null;
  renderArm(points);
  renderJacobian(J);
  renderQdotSpace(J, solution);
  const basis = nullspaceBasis(J);
  const lines = [
    `q = [${{q.map(value => value.toFixed(4)).join(", ")}}]`,
    `TCP = [${{points.at(-1).map(value => value.toFixed(4)).join(", ")}}]`,
    `J(q) =\\n${{matrixString(J)}}`,
  ];
  if (desiredVelocity && solution) {{
    const snapLabel = desiredVelocitySnapped ? " (snapped to span)" : "";
    lines.push(`v_des${{snapLabel}} = [${{desiredVelocity.map(value => value.toFixed(4)).join(", ")}}]`);
    lines.push(`${{solution.reachable ? "velocity reachable" : "velocity unreachable"}}: min-norm qdot = [${{solution.qdot.map(value => value.toFixed(4)).join(", ")}}], residual=${{solution.residual.toExponential(2)}}`);
  }} else {{
    lines.push("Click the Jacobian plot to select desired Cartesian velocity.");
  }}
  if (CFG.numLinks === 3) {{
    lines.push(`nullspace dim = ${{basis.length}}`);
    if (basis.length > 0) lines.push(`qdot_null = [${{basis[0].map(value => value.toFixed(4)).join(", ")}}], J qdot_null ≈ [${{[dot(J[0], basis[0]), dot(J[1], basis[0])].map(value => value.toExponential(1)).join(", ")}}]`);
  }}
  document.getElementById("status").textContent = lines.join("\\n");
  setTimeout(() => {{
    installPlotAreaClick("arm", handleArmClick);
    installPlotAreaClick("jacobian", handleJacobianClick);
  }}, 0);
}}

buildControls();
render();

function dataCoordsFromClick(plotDiv, event) {{
  const layout = plotDiv._fullLayout;
  if (!layout || !layout._size || !layout.xaxis || !layout.yaxis) return null;
  const rect = plotDiv.getBoundingClientRect();
  const plotX = event.clientX - rect.left - layout._size.l;
  const plotY = event.clientY - rect.top - layout._size.t;
  if (plotX < 0 || plotX > layout._size.w || plotY < 0 || plotY > layout._size.h) {{
    return null;
  }}
  const xRange = layout.xaxis.range;
  const yRange = layout.yaxis.range;
  const x = xRange[0] + (plotX / layout._size.w) * (xRange[1] - xRange[0]);
  const y = yRange[1] - (plotY / layout._size.h) * (yRange[1] - yRange[0]);
  return [x, y];
}}

function handleArmClick(coords) {{
  target = coords;
  const result = inverseKinematics(target, q);
  if (result.success) q = result.q;
  syncControls();
  render();
}}

function handleJacobianClick(clickedVelocity) {{
  const J = jacobian(q);
  const projection = projectToColumnSpace(J, clickedVelocity);
  if (projection.rank === 1 && projection.distance <= CFG.snapDistance) {{
    desiredVelocity = projection.projected;
    desiredVelocitySnapped = true;
  }} else {{
    desiredVelocity = clickedVelocity;
    desiredVelocitySnapped = false;
  }}
  render();
}}

function installPlotAreaClick(plotId, callback) {{
  const plotDiv = document.getElementById(plotId);
  const dragLayer = plotDiv.querySelector(".nsewdrag");
  if (!dragLayer || dragLayer.dataset.coordClickBound === "true") return;
  dragLayer.dataset.coordClickBound = "true";
  dragLayer.addEventListener("click", event => {{
    const coords = dataCoordsFromClick(plotDiv, event);
    if (!coords) return;
    callback(coords);
  }});
}}

document.getElementById("arm").on("plotly_click", event => {{
  const point = event.points[0];
  handleArmClick([point.x, point.y]);
}});

document.getElementById("jacobian").on("plotly_click", event => {{
  const point = event.points[0];
  handleJacobianClick([point.x, point.y]);
}});
</script>
</body>
</html>"""


def write_plotly_app(
    *,
    num_links: int,
    initial_q: list[float],
    title: str,
    output: str | Path | None = None,
    open_browser: bool = False,
) -> Path:
    html = html_for_planar_arm_app(
        num_links=num_links,
        initial_q=initial_q,
        title=title,
    )
    if output is None:
        output_path = Path(tempfile.gettempdir()) / f"planar_arm_{num_links}link_plotly.html"
    else:
        output_path = Path(output)
    output_path.write_text(html, encoding="utf-8")
    if open_browser:
        webbrowser.open(output_path.resolve().as_uri())
    return output_path
