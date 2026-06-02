# RiverTemperaturesML

**A Machine Learning & Physics-Informed Framework for River Water Temperature Forecasting (v1.0)**

`RiverTemperaturesML` is a research-grade Python framework designed to predict and forecast 24-hour river water temperatures using standard meteorological forcings. It leverages a combination of standard Multi-Layer Perceptrons (MLPs), Physics-Informed Neural Networks (PINNs), and pure physics-based equations to deliver accurate and physically constrained models.

---

## 👨‍🔬 Author
**Tej Sai Kakumanu**  
*University of Massachusetts Dartmouth*  

## 👨‍🔬 Author
**Siqi Li**  
*University of Massachusetts Dartmouth*  

This repository was developed and configured to streamline the training and evaluation of sequential neural networks operating on weather data.

---

## 🛠 Features
- **Neural Network Architectures**: Includes specialized `Net24` and `NetTune` models built in PyTorch to forecast 24 consecutive hours of water temperatures.
- **Physics-Informed Constraints (PINNs)**: Integrates strict energy balance equations (shortwave, longwave, sensible, and latent heat fluxes) directly into the loss function.
- **Physical Baselines (EQUATIONS)**: Provides purely empirical thermodynamic models as a performance baseline.
- **Consumer-Ready CLI**: Fully functional command-line interface using `Typer` and `Rich` for effortless, interactive model training and evaluations.
- **Automated Plotting**: Automatically generates high-quality RMSE scatter plots and stitched multi-horizon prediction timeseries using standard Matplotlib routines.

---

## 📦 Installation

To install `RiverTemperaturesML` so the CLI wrapper is available globally across your environment:

1. Clone the repository:
   ```bash
   git clone https://github.com/username/RiverTemperaturesML.git
   cd RiverTemperaturesML
   ```

2. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install the package using pip:
   ```bash
   pip install -e .
   ```

*(Installing with the `-e` flag keeps the package in "editable" mode so you can modify the source code while still accessing the `rivertemp` command everywhere.)*

---

## 🚀 CLI Usage

The `rivertemp` command exposes multiple sub-commands. Below are some common use cases:

### 1. Training a Standard MLP
Train a purely data-driven model using your observed `.dat` files. 

```bash
rivertemp train mlp --data-file workspace/obs/Training_Data_OBS.dat --epochs 10000 --lr 0.0001
```

### 2. Training a PINN (Physics-Informed Neural Network)
Train a network that uses both data and physical thermodynamic equations to penalize predictions that violate the law of conservation of energy.

```bash
rivertemp train pinn --data-file workspace/obs/Training_Data_OBS.dat --epochs 10000 --physics-weight 0.5
```

*(By default, all trained models, their weights (`model_24h.pt`), training plots, and `README.txt` diagnostic summaries are saved inside the `workspace/models/` directory.)*

### 3. Predicting & Evaluating a 24h Horizon
Run a trained model against an unseen testing dataset and automatically plot the resulting forecast.

```bash
rivertemp predict run --data-file workspace/obs/Testing_Data_OBS.dat --model-type MLP --model-path workspace/models/Day/MLP/10000epochs/Training_Data_OBS_model --horizon 96 --window 24
```
This command will read the provided model weights, execute sequential 24-hour predictions rolling across the timeframe, and stitch them together into a final `Forecast_..._Stitched.png` graph.

---

## 📂 Repository Structure

- `notebooks/` - Contains the `RiverTemp_Comprehensive_Manual.ipynb` walkthrough for researchers.
- `src/rivertemp/cli.py` - The main Typer interface. Handles user input and argument parsing.
- `src/rivertemp/core/` - The underlying mathematics and architectures:
  - `network.py`: PyTorch model blueprints (`Net24`, `NetTune`).
  - `numerical_model.py`: Pure physics equations used for the PINN loss logic.
  - `nn_models.py`: High-level wrapper classes (e.g. `RiverTempNN24NoMonth`) coordinating data splits, normalization, and the training loop.
  - `figure_manager.py`: Custom `Plotter` class for formatting scientific graphs.
- `src/rivertemp/engine/` - Contains the evaluation engine (`engine_24h.py`) responsible for generating multi-day forecast timeseries from pre-trained networks.

