"""
Batch CP2K DFT single-point reference runner and MACE model evaluator.

Reads trajectory frames from an extended XYZ file (`selected.extxyz`), runs
ASE CP2K single-point calculations using `template.inp`, saves DFT reference
energies and forces (`REF_energy`, `REF_forces`) to `cp2k_dft_ref.xyz`, and
optionally evaluates a MACE model on those reference configurations while
generating energy and force comparison scatter plots.

Set `SAME_STRUCTURE = True` for trajectories with identical atom counts,
species ordering, and cells so the persistent CP2K shell process is reused.
Set `SAME_STRUCTURE = False` when frames differ in composition, atom ordering,
or cell dimensions so a fresh CP2K calculator is created per frame.
"""

import os
import sys

# Set thread environment variables before importing numerical/ML libraries
os.environ["OMP_NUM_THREADS"] = "32"
os.environ["OPENBLAS_NUM_THREADS"] = "32"
os.environ["MKL_NUM_THREADS"] = "32"

import matplotlib.pyplot as plt
import numpy as np
from ase.calculators.cp2k import CP2K
from ase.io import read, write
from sklearn.metrics import r2_score, root_mean_squared_error

SAME_STRUCTURE = True  # If all frames have the same elements, order of elements, and number of atoms. (Common for random frames in a MD simulation)
MACE_COMPARE = True    # If to use MACE eval functions to compare DFT and MACE models.

INPUT_TRAJ = "selected.extxyz"
TEMPLATE_FILE = "template.inp"
OUTPUT_FILE = "cp2k_dft_ref.xyz"
MACE_MODEL_PATH = (
    "/home/h.jack/MACE_train/LAMMPS_MACE_degradation/mace_V11_active_learning.model"
)
EVAL_OUTPUT_FILE = "evaluation.xyz"


def create_cp2k_calc(base_inp, label="cp2k"):
    """Create a fresh ASE CP2K shell calculator instance."""
    return CP2K(
        command="cp2k.ssmp --shell",
        inp=base_inp,
        basis_set=None,        # Defined in template.inp
        basis_set_file=None,   # Defined in template.inp
        potential_file=None,   # Defined in template.inp
        pseudo_potential=None, # Defined in template.inp
        xc=None,               # Defined in template.inp
        cutoff=None,           # Defined in template.inp
        charge=0,
        max_scf=200,
        stress_tensor=False,   # Set True if you need REF_stress
        label=label,
    )


def close_calc_safely(calc):
    """Close a CP2K calculator cleanly if it exposes a close method."""
    if calc is not None and hasattr(calc, "close"):
        try:
            calc.close()
        except Exception:
            pass


def error_calc(true, pred):
    """Compute R^2 and RMSE between true and predicted arrays."""
    true_arr = np.asarray(true).ravel()
    pred_arr = np.asarray(pred).ravel()
    r2 = r2_score(true_arr, pred_arr)
    rmse = root_mean_squared_error(true_arr, pred_arr)
    return r2, rmse


def plot_mace_eval(xyz_file):
    """Plot MACE vs. DFT reference energies and forces across all frames."""
    frames = read(xyz_file, index=":")
    if not frames:
        raise ValueError(f"No frames found in '{xyz_file}'.")

    dft_energy = np.array([atoms.info["REF_energy"] for atoms in frames])
    mace_energy = np.array([atoms.info["energy"] for atoms in frames])

    dft_forces = np.vstack([atoms.arrays["REF_forces"] for atoms in frames]).ravel()
    mace_forces = np.vstack([atoms.arrays["forces"] for atoms in frames]).ravel()

    # Energy parity plot
    plt.figure()
    plt.scatter(mace_energy, dft_energy, alpha=0.8)
    plt.xlabel("mace_energy")
    plt.ylabel("dft_energy")
    plt.title("Energy comparison plot")
    r2_e, rmse_e = error_calc(dft_energy, mace_energy)
    stats_text_e = f"$R^2$ = {r2_e:.4f}\nRMSE = {rmse_e:.4f}"
    plt.text(
        0.05,
        0.95,
        stats_text_e,
        transform=plt.gca().transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="gray"),
    )
    plt.savefig("energy.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Force parity plot
    plt.figure()
    plt.scatter(mace_forces, dft_forces, alpha=0.8)
    plt.xlabel("mace_forces")
    plt.ylabel("dft_forces")
    plt.title("Force comparison plot")
    r2_f, rmse_f = error_calc(dft_forces, mace_forces)
    stats_text_f = f"$R^2$ = {r2_f:.4f}\nRMSE = {rmse_f:.4f}"
    plt.text(
        0.05,
        0.95,
        stats_text_f,
        transform=plt.gca().transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="gray"),
    )
    plt.savefig("force.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    # 1. Load the trajectory (index=":" reads all frames)
    traj = read(INPUT_TRAJ, index=":")

    # 2. Load the base CP2K input template
    with open(TEMPLATE_FILE, "r", encoding="utf-8") as f:
        base_inp = f.read()

    if os.path.exists(OUTPUT_FILE):
        os.remove(OUTPUT_FILE)

    # 3. Configure and run CP2K single-point calculations
    calc = create_cp2k_calc(base_inp, label="frame_000")

    try:
        for i, atoms in enumerate(traj):
            print(f"Running DFT single-point on frame {i + 1}/{len(traj)}...")
            frame_name = f"frame_{i:03d}"

            if not SAME_STRUCTURE and i > 0:
                close_calc_safely(calc)
                calc = create_cp2k_calc(base_inp, label=frame_name)
            else:
                calc.label = frame_name

            # Preserve original MACE predictions under custom info/array keys if present
            if "energy" in atoms.info:
                atoms.info["MACE_energy"] = atoms.info.pop("energy")
            if "forces" in atoms.arrays:
                atoms.arrays["MACE_forces"] = atoms.arrays.pop("forces")

            # Attach calculator and compute DFT energy & forces
            atoms.calc = calc
            dft_energy = atoms.get_potential_energy()
            dft_forces = atoms.get_forces()

            # Store with MACE-compatible reference keys (REF_energy, REF_forces)
            atoms.info["REF_energy"] = dft_energy
            atoms.arrays["REF_forces"] = dft_forces
            if calc.results.get("stress") is not None:
                atoms.info["REF_stress"] = atoms.get_stress()

            # Clear calculator before writing so ASE writes custom REF_ keys cleanly
            atoms.calc = None
            write(OUTPUT_FILE, atoms, append=True)
    finally:
        close_calc_safely(calc)

    print("Batch calculation complete!")

    # 4. Evaluate MACE model against CP2K reference outputs and plot errors
    if MACE_COMPARE:
        print("Preparing comparison...")
        from mace.cli.eval_configs import main as eval_configs_main

        original_argv = sys.argv
        sys.argv = [
            "mace_eval_configs",
            "--configs", OUTPUT_FILE,
            "--model", MACE_MODEL_PATH,
            "--output", EVAL_OUTPUT_FILE,
            "--batch_size", "4",
        ]
        try:
            eval_configs_main()
        except Exception as exc:
            print(f"MACE evaluation failed: {exc}")
            return
        finally:
            sys.argv = original_argv

        plot_mace_eval(EVAL_OUTPUT_FILE)


if __name__ == "__main__":
    main()