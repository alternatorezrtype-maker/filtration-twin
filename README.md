# Packed-Bed Filtration Digital Twin

A Streamlit app that predicts pressure drop, pump power and particle removal in a small packed-bed water filter.

It also compares the predictions with lab readings, calibrates the models to your rig and searches for the best design.

## Setup

You need Python 3.11 or newer. From this folder:

```powershell
python -m pip install -r requirements.txt
```

```powershell
python -m streamlit run app.py
```

To run the tests:

```powershell
python -m pip install -r requirements-dev.txt
```

```powershell
python -m pytest
```

If you use a virtual environment on Windows, keep the project in a short path such as `C:\projects\filtration_twin`. Very long paths can break package installation.

## Put it online (Streamlit Community Cloud)

1. Sign in to [GitHub](https://github.com) and create a new repository.
2. Choose "uploading an existing file" and drag in everything **inside** this folder, not the folder itself. `app.py`, `requirements.txt` and `.streamlit` must sit at the top level. Commit.
3. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub and choose "Create app".
4. Pick the repository and branch, and set the main file path to `app.py`.
5. In the advanced settings choose Python 3.12 or newer, then deploy.

Online, each visitor's data and rig profiles are private to their browser tab and are lost when it closes or reloads, so download profiles as JSON. Live Arduino readings work only when the app runs on your own computer.

## Pages

| Page | What it does |
|---|---|
| Home | Summary of the current design |
| Simulator | All outputs, warnings, charts, Monte Carlo uncertainty and optional clogging |
| Parametric Sweeps | Vary one input, or map two at once |
| Media Comparison | Five materials under the same conditions |
| Experiment Planner | Test matrix with predictions and pump/sensor checks, as CSV |
| Data Import & Validation | Enter, upload or stream readings and compare them with the predictions |
| Model Calibration | Fit the models to your rig and save a profile |
| Optimization | Best design within your limits, and the energy/removal trade-off |
| Rig Build Guide | Layout, parts, sensor sizing, porosity calculator, checklist and procedure |

Sidebar settings carry across pages. Tables download as CSV, and the camera button on each chart saves a PNG.

## Models

Pressure drop and removal are independent. `core/hydraulics.py` and `core/filtration.py` never import each other, and a test enforces this.

**Hydraulics**
- Ergun equation with adjustable constants (A = 150, B = 1.75) and effective diameter Φ·d_p.
- Re_p = ρ·v·Φ·d_p/μ and Re_mod = Re_p/(1 − ε). The flow regime uses Re_mod: below 10 laminar, 10–1000 transitional, above 1000 turbulent.
- Optional Mehta–Hawley wall correction.
- Fittings loss is added to pump power only, never to the bed pressure drop.
- Water density from Kell (1975) and viscosity from a Vogel-type equation, valid from 5 to 60 °C.

**Particle removal** (an estimate until calibrated with turbidity data)
- *Tufenkji–Elimelech (2004)*, the default, and *Yao et al. (1971)*. Both use the attachment efficiency α, the main value to calibrate.
- *Contact time*, a simple empirical model: C/C₀ = exp[−k·f·(0.7 mm/d_p)ⁿ·L/v]. The values of k, f and n are assumptions, not literature values.

**Clogging** (optional, off by default; `core/clogging.py`)
- Iwasaki depth filtration with capture that fades as the bed fills. The deposit lowers the porosity used in Ergun, layer by layer.
- This is the only place where the two models are linked. Deposit capacity and density are assumptions until you fit them to a long run.

**Upward flow:** switch on "Water flows upwards" under Hydraulic options to be warned before the flow lifts the bed.

**Uncertainty:** tolerances on porosity, grain size, sphericity and flow are read as 95% limits of independent normal distributions. Uncertainty in the models themselves is not included.

## Lab data format

One row per reading. Units are part of the column names. Only the first two columns are required.

| Column | Meaning |
|---|---|
| `Q_lpm` | Flow rate, L/min (`Q_mlpm` for mL/min) |
| `dP_measured_kPa` | Measured pressure drop, kPa (`dP_measured_Pa` for Pa) |
| `NTU_in`, `NTU_out` | Inlet and outlet turbidity |
| `dP_baseline_kPa` | Empty-column reading at the same flow; it is subtracted |
| `run_id`, `replicate`, `timestamp` | Labels |
| `media` | `silica_sand`, `gravel`, `activated_carbon`, `ceramic_beads`, `glass_beads` or `custom` |
| `d_p_mm`, `L_cm`, `D_cm`, `T_C`, `porosity`, `sphericity` | Bed and water properties |

- Headers such as `Flow Rate (L/min)`, `Measured ΔP (kPa)`, `Inlet Turbidity (NTU)` and `Outlet Turbidity (NTU)` also work.
- Blank bed properties come from the sidebar for the material selected there, and from the media library for the others.
- Rows with errors are listed and left out. Planned runs with no readings yet are skipped.
- `data/sample_experiment.csv` is **synthetic**. It was generated with A = 175, B = 2.1 and α = 0.22 plus noise, by `python -m core.sample_data`.

## How to calibrate

1. Plan runs on the Experiment Planner page and download the CSV.
2. Run the empty column first, then the packed bed. Fill in the readings.
3. Upload the file on the Data Import & Validation page and look for outliers.
4. On the Model Calibration page, fit the pressure drop and the removal, then save a profile.
5. The profile is now selected in the sidebar and used on every page. Profiles are JSON files in `profiles/`.

Points to watch:
- **B needs fast flow.** In slow flow through fine sand, B has almost no effect and cannot be found. Use larger grains or higher flow, or fit A only. The app warns you.
- **Porosity is fitted on its own.** It cannot be separated from A and B, because both change the curve in the same way. A fitted porosity is used for pressure drop only, never for removal.
- **α depends on the assumed particle size and density.** They are saved with the profile; change them and the calibration no longer applies.

## Optimization

Choose a goal (lowest pump power, lowest energy per m³ or highest removal), a minimum removal, a maximum pressure drop and a target flow rate. Bed height, grain size, flow and material can vary within the ranges you set.

- Each material is scanned on a grid, then refined with `scipy.optimize.minimize` (SLSQP).
- If nothing meets the targets, the page says what limits each material.
- Designs land exactly on your limits, so build in a margin.
- With a rig profile selected, the search uses your calibrated constants.

## Live sensor readings

On the Data Import & Validation page, switch on "Live sensor readings". The device must send one line per reading over serial:

```
Q_lpm,dP_kPa,NTU_in,NTU_out
0.203,1.18,19.8,8.4
```

Turbidity is optional. Lines starting with `#`, and lines that do not fit the format, are ignored. Convert sensor signals to these units on the Arduino. Only one program can use the port, so close the Arduino Serial Monitor first. A built-in demo device lets you try the view without hardware.

## Material defaults

| Material | d_p (mm), range | ε, dense–loose | Φ | ρ_s (kg/m³) | Basis |
|---|---|---|---|---|---|
| Silica sand | 0.7 (0.4–1.2) | 0.42 (0.38–0.47) | 0.80 | 2650 | Literature |
| Gravel | 3.0 (2–10) | 0.41 (0.37–0.46) | 0.70 | 2650 | Assumption |
| Activated carbon | 1.0 (0.6–2.4) | 0.50 (0.45–0.55) | 0.75 | 1400, water-filled | Literature |
| Ceramic beads | 1.5 (0.5–3) | 0.40 (0.37–0.43) | 0.95 | 2400 | Assumption |
| Glass beads | 1.0 (0.25–3) | 0.38 (0.36–0.40) | 1.00 | 2500 | Literature |

Sources are in `data/media_library.yaml`, which you can edit. Check them against the original texts before citing them in a report, and measure your own media wherever you can.

## Using the models without the app

```python
from dataclasses import replace
from core.simulation import SimulationInputs, run

base = SimulationInputs()               # SI units
result = run(replace(base, bed_height=0.45))
print(result.hydraulics.dp_bed, "Pa")
print(result.filtration.removal)
```

## Limitations

- Clean bed unless clogging is switched on, and the clogging constants are uncalibrated.
- Uniform packing, steady downflow and one suspended-particle size.
- No straining, and no adsorption on activated carbon.
- The removal theory assumes slow flow and is least reliable for large grains and high flow rates.

## Why rig readings differ from Ergun

| Cause | Effect on measured ΔP | What to do |
|---|---|---|
| Wall effects when D/d_p is below about 10 | Channelling lowers it; wall friction raises it | Use a wider column or finer media |
| Trapped air | Raises it and makes it drift | Fill slowly from below, pack under water, degas the water |
| Fittings, mesh and tubing | Raises it | Put the taps next to the bed and subtract an empty-column run |
| Porosity error or uneven packing | Either way; 5% in ε is roughly 20–25% in ΔP | Measure ε by water displacement, pack in layers, repeat the packing |
| Channelling | Lowers it, and lowers removal | Use a flow distributor and keep the column vertical |
| Sensor zero offset | Shifts every reading | Zero at no flow with both lines full of water, then check with a water column |
| Clogging during a run | Raises it over time | Measure ΔP with clean water first, then run the turbidity test |

## References

- Ergun (1952), *Chem. Eng. Prog.* 48, 89–94
- Mehta & Hawley (1969), *Ind. Eng. Chem. Process Des. Dev.* 8, 280–282
- Yao, Habibian & O'Melia (1971), *Environ. Sci. Technol.* 5, 1105–1112
- Tufenkji & Elimelech (2004), *Environ. Sci. Technol.* 38, 529–536
- Kell (1975), *J. Chem. Eng. Data* 20, 97–105
- Iwasaki (1937), *J. AWWA* 29, 1591–1602
- Scott (1960), *Nature* 188, 908–909
- Crittenden et al. (2012), *MWH's Water Treatment: Principles and Design*, 3rd ed.
