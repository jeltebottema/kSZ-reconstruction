# kSZ-reconstruction monorepo

The research codebase for the kSZ × 21cm cross-correlation work — five subfolders managed as a single uv workspace.

## Layout

| Subfolder | Purpose |
|---|---|
| `ksz_core/` | Shared utilities (cosmology, GRIZZLY loaders, linear continuity reconstruction, HERA noise, FFT helpers, diagnostics, plotting). v0.2.0. |
| `ksz_reconstruction/` | Paper-side analysis code that produced the MNRAS draft. |
| `noise_analysis/` | HERA / SKA-low noise via `py21cmsense`, plus the canonical GRIZZLY loader. |
| `noisy_reconstruction/` | Dual QE + ML reconstruction pipeline under realistic noise. |
| `non_gaussian/` | Exploratory kSZ non-Gaussianity (Will collaboration, scope being defined). |

## Setup

```bash
# 1. (one-time, macOS only) make sure brew has libomp + gsl + fftw
brew install libomp gsl fftw

# 2. point the compiler at libomp's keg-only headers when syncing
export CPPFLAGS="-I$(brew --prefix libomp)/include -I/opt/homebrew/include"
export LDFLAGS="-L$(brew --prefix libomp)/lib -L/opt/homebrew/lib"

# 3. install everything into one .venv at the monorepo root
uv sync --all-packages

# 4. verify
.venv/bin/python -c "import ksz_core; from ksz_core.cosmology import Constants; print(Constants.paper_fiducial())"
```

After step 3 there's one `.venv/` at the root with all five workspace members installed editable. Sister-subfolder imports work without `sys.path` gymnastics.

`py21cmfast` (a transitive dep via `tuesday-eor`) is what needs `libomp` + `gsl`; without the env-var dance in step 2, its build fails. Once it's built and cached, subsequent `uv sync` runs are fast and don't need the env vars.

## Cosmology

Fiducial values per **Shaw et al. 2025 §1** (arXiv:2409.03255), "adapted from Hinshaw et al. 2013" (WMAP9):

```python
H_0 = 70 km/s/Mpc        Ω_m = 0.27
Ω_Λ = 0.73               Ω_b = 0.044
h   = 0.7                Y_He = 0.24
```

In `ksz_core`:

```python
from ksz_core.cosmology import Constants
c = Constants.paper_fiducial()    # the values above
```

N-body chain: PRACE4LOFAR / `cubep3m` (Harnois-Déraps et al. 2013). 500 h⁻¹Mpc box, 600³ voxels, 63 coeval cubes z=6.1–15.6.

## Running tests

```bash
uv run --with pytest python -m pytest ksz_core/tests/ -q
# 64 passed
```

## Reproducing Bottema et al. (MNRAS)

*Probing the Epoch of Reionization by reconstructing the velocity contribution to the patchy kSZ signal from 21-cm maps*, J. Bottema, S. Zaroubi, P. D. Meerburg, Y.-Z. Ma and R. Ghara (submitted to MNRAS).

The GRIZZLY figures come from one entry point:

```bash
.venv/bin/python ksz_reconstruction/functions/generate_all_plots.py paper
```

It needs the 51 GRIZZLY snapshots (z = 6.06–12.05, 600³, ~205 GB) in `data/grizzly/`, linked as `ksz_reconstruction/data_raghu`. They were produced by R. Ghara and are available on reasonable request. The run loads one snapshot at a time (~20 GB RAM) and takes about two hours on a laptop. Output goes to `ksz_reconstruction/plots_paper/`.

| Paper figure | File | Function in `generate_all_plots.py` |
|---|---|---|
| Fig. 1 | `xhi_dTb_midpoint_reionization.png` | `plot_xhi_and_dTb_midpoint` |
| Fig. 2 | `velocity_scatter_3d_vs_2d_comparison.png` | `plot_velocity_scatter_comparison(9.771, 6.905)` |
| Fig. 3 | `ksz_maps_true_vs_reconstructed.png` | `plot_true_vs_reconstructed_ksz_maps(12.048, 6.905)` |
| Fig. 4 | `velocity_correlation_combined.png` | `analyze_single_redshift` → `plot_velocity_correlation_combined` |
| Fig. 5 | `correlation_vs_xhi_real_and_fourier.{png,pdf}` | `analyze_single_redshift` → `plot_ksz_correlation_ell3000` |
| Fig. B1 | `one_plus_R_vs_neutral_fraction.pdf` | `measure_R_kz_all` → `plot_one_plus_R_vs_neutral_fraction` |
| Fig. C1 | `model_dependence_comparison.png` | 21cmFAST runs by A. Stoica, not yet in this repository |

`plots_paper/paper_derived_data.npz` holds the per-redshift numbers behind Figs 4, 5 and B1 (correlation coefficients, r(k), kSZ power, R(k)), plus the correlation of each reconstruction with the full light-cone kSZ map (Section 4.3). Figs 4 and 5 can be re-plotted from it without the snapshots:

```bash
.venv/bin/python ksz_reconstruction/functions/generate_all_plots.py replot
```

Conventions used for the paper:

- **Velocity estimator.** v_21 applies the linear continuity relation to δ_21 = δT_b/⟨δT_b⟩ − 1 (paper Eq. 15), with the physical sign, so it follows the true velocity before reionization. Some exploratory functions in `generate_all_plots.py` still plot −δT_b and say so in their labels.
- **Redshift-space distortions.** The paper omits the RSD term in δT_b, so `INCLUDE_RSD = False`. If enabled, `rsd_factor` uses H / (H + (1+z) dv/dr), capped at 0.2 H as in 21cmFAST.
- **k → ℓ.** ℓ = k χ with k in h/Mpc and χ in Mpc/h (`ksz_core.cosmology.k_to_ell`), using each snapshot's own redshift.
- **Electron density.** Helium is singly ionized during the EoR: n_e,0 ∝ 1 − 3Y_He/4. This changes only the µK scale of the maps, not any correlation coefficient.
- **Map comparison.** Figs 3 and 5 correlate the reconstruction of each redshift with the true kSZ of the same redshift. `analyze_stitched_full_ksz_vs_individual(lightcone_slab=True)` correlates it with the full map stitched from thin slabs of all snapshots.
