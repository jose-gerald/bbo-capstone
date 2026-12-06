
from pathlib import Path

import numpy as np

base_dir = Path(__file__).resolve().parent.parent / "initial_data"

for i in range(1, 9):
    folder = base_dir / f"function_{i}"

    X = np.load(folder / "initial_inputs.npy")
    y = np.load(folder / "initial_outputs.npy")

    print(f"\n{'=' * 20} Function {i} {'=' * 20}")
    print(f"Inputs shape:  {X.shape}")
    print(f"Outputs shape: {y.shape}")
    print("\nInitial inputs:")
    print(X)
    print("\nInitial outputs:")
    print(y)
