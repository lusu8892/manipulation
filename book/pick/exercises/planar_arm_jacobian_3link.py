from pathlib import Path
import sys
import argparse

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from book.pick.exercises.planar_arm_plotly_utils import (
    forward_kinematics_general,
    jacobian_general,
    nullspace_basis,
    solve_joint_velocity,
    write_plotly_app,
    wrap_to_pi,
)


def forward_kinematics(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = forward_kinematics_general(q)
    return points[0], points[1], points[2]


def jacobian(q: np.ndarray) -> np.ndarray:
    return jacobian_general(q)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a Plotly three-link arm app.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--open", action="store_true", help="Open the generated HTML.")
    args = parser.parse_args()
    output_path = write_plotly_app(
        num_links=3,
        initial_q=[0.3, 0.7, -0.5],
        title="Three-Link Planar Arm",
        output=args.output,
        open_browser=args.open,
    )
    print(f"Wrote Plotly app to {output_path}")
    print("Open this file in a browser. It uses Plotly.js from the CDN.")


if __name__ == "__main__":
    main()
