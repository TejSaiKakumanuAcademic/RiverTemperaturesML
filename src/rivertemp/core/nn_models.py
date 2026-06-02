"""
rivertemp.core.nn_models

Author: Tej Sai Kakumanu
Affiliation: University of Massachusetts Dartmouth
Date: 2026-06-02

Description:
This script houses the main neural network wrapper classes, such as RiverTempNN24NoMonth. 
These classes coordinate the data loading, normalization, train/test splitting, and 
the full training loop for the PyTorch networks. They also integrate the physics 
loss logic (PINN) by calculating heat fluxes based on meteorological forcings.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from datetime import datetime

# Local package imports (Migration: fixed from absolute to relative)
from .network import Net24, NetTune, Net24_v2
from .figure_manager import Plotter

# Default Saves directory within workspace
_DEFAULT_SAVES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "workspace", "models"
)




# ==================================================================================================
# 2. RiverTempNN24NoMonth (Standalone: Base Logic Embedded, No MONTH)
# ==================================================================================================
class RiverTempNN24NoMonth:
    """
    Standalone 24-hour river temperature PINN.
    - Does NOT use 'MONTH' feature.
    - Embeds base functionality (no explicit inheritance from RiverTempNN).
    """
    def __init__(self, data_file, lr, epochs, PINN_weight, skip_units=False,
                 output_dir: str = None, use_timestamp: bool = True):
        """
        Args:
            output_dir (str, optional): Directory to save model checkpoints and run artifacts.
                If None, defaults to workspace/models/<timestamp>/. Additive arg — all original
                parameters are preserved unchanged.
            use_timestamp (bool): If True, appends a timestamp folder to the output path.
        """
        self.lr = lr
        self.epochs = epochs
        self.loss2_weight = PINN_weight
        self._output_dir_override = output_dir
        self.use_timestamp = use_timestamp

        # Load Data
        if skip_units:
            self.df = pd.read_csv(data_file, sep=r'\s+', skiprows=[1])
        else:
            self.df = pd.read_csv(data_file, sep=r'\s+')

        # Define Variables (NO MONTH)
        self.forcing_vars = ["ALBEDO", "CLOUD", "PRECIP", "RH", "SWDOWN", "T2", "WSPD", "DISCHARGE"]
        self.temp_vars = ["WT_n", "WT_predict"]
        self.variables_to_norm = self.forcing_vars + self.temp_vars

        # Setup Device
        if torch.cuda.is_available():
            self.DEVICE = torch.device('cuda')
        elif torch.backends.mps.is_available():
            self.DEVICE = torch.device('mps')
        else:
            self.DEVICE = torch.device('cpu')

        self.norm_stats = {}
        self.randomseed = 10
        self._setup_run_directory()
        self.plotter = Plotter(self.run_save_path)

        # Set random seed for consistent data splitting and weight initialization
        np.random.seed(self.randomseed)
        torch.manual_seed(self.randomseed)

        # Preprocess Date
        try:
            self.df['DATE_OBJ'] = pd.to_datetime(self.df['DATE'], format='%Y-%m-%d_%H')
        except:
            self.df['DATE_OBJ'] = pd.to_datetime(self.df['DATE'])

    def _setup_run_directory(self):
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        # Migration: If output_dir was provided, use it. Otherwise, use default workspace path.
        if self._output_dir_override is not None:
            base_dir = self._output_dir_override
        else:
            base_dir = _DEFAULT_SAVES_DIR

        if self.use_timestamp:
            self.run_save_path = os.path.join(base_dir, timestamp)
        else:
            self.run_save_path = base_dir
            
        os.makedirs(self.run_save_path, exist_ok=True)

        with open(os.path.join(self.run_save_path, "README.txt"), "w") as f:
            f.write(f"Timestamp: {timestamp}\nLR: {self.lr}\nEpochs: {self.epochs}\nPINN Weight: {self.loss2_weight}\nModel: RiverTempNN24NoMonth\nRandom Seed: {self.randomseed}\n")

    def normalise_adaptive(self, var, val=None, update_stats=False):
        def normalise_one(v, val_to_norm):
            np_vals = np.array(self.df[v][1:].astype(np.float64))
            min_data, max_data = np.min(np_vals), np.max(np_vals)
            if update_stats:
                self.norm_stats[v] = (min_data, max_data)
            min_comb, max_comb = self.norm_stats[v]
            values_to_process = np_vals if val_to_norm is None else np.array(val_to_norm)
            if max_comb - min_comb == 0: return values_to_process * 0.0
            return (values_to_process - min_comb) / (max_comb - min_comb)

        if isinstance(var, list):
            return {v: normalise_one(v, None if val is None else val[i]) for i, v in enumerate(var)}
        else:
            return normalise_one(var, val)



    def evaluate_hourly_error(self, net, X_tensor, y_tensor, label="Set"):
        """
        Calculates RMSE for each of the 24 hours.
        Returns: numpy array of shape (24,) containing RMSE per hour.
        """
        net.eval()
        with torch.no_grad():
            preds_norm = net(X_tensor).cpu().numpy()

        y_true_norm = y_tensor.cpu().numpy()

        min_p, max_p = self.norm_stats['WT_predict']
        preds_denorm = preds_norm * (max_p - min_p) + min_p
        true_denorm = y_true_norm * (max_p - min_p) + min_p

        sq_diff = (preds_denorm - true_denorm) ** 2
        mse_per_hour = np.mean(sq_diff, axis=0)
        rmse_per_hour = np.sqrt(mse_per_hour)

        return rmse_per_hour

    def run(self, tune=False, use_tuning=False, show_plots=True, use_v2_net=False):
        print("Starting RiverTempNN24NoMonth Model Training...")

        # --- 1. Data Splitting (24h Continuity) ---
        dates = self.df['DATE_OBJ']
        time_diffs = dates.shift(-24) - dates
        valid_mask = (time_diffs == pd.Timedelta(hours=24))
        valid_indices = np.where(valid_mask)[0]

        population = valid_indices[valid_indices >= 1]
        print(f"Valid 24h segments: {len(population)}")

        train_size = int(0.6 * len(population))
        tune_size = int(0.2 * len(population))

        randRows_Train = np.sort(np.random.choice(population, size=train_size, replace=False))
        remaining = np.setdiff1d(population, randRows_Train)
        randRows_Tune = np.sort(np.random.choice(remaining, size=tune_size, replace=False))
        randRows_Test = np.sort(np.setdiff1d(remaining, randRows_Tune))

        # --- 2. Normalization ---
        for v in self.variables_to_norm:
            vals = self.df[v].iloc[randRows_Train].values.astype(float)
            self.norm_stats[v] = (np.min(vals), np.max(vals))

        df_norm = self.df.copy()
        for v in self.variables_to_norm:
            min_v, max_v = self.norm_stats[v]
            vals = self.df[v].values.astype(float)
            if max_v - min_v != 0:
                df_norm[v] = (vals - min_v) / (max_v - min_v)
            else:
                df_norm[v] = 0.0

        # --- Tensor Creation ---
        def create_tensors(rows):
            batch_inputs, batch_targets = [], []
            for r in rows:
                slice_df = df_norm.iloc[r: r + 24]
                forcing_flat = []
                for var in self.forcing_vars:
                    forcing_flat.extend(slice_df[var].values)
                initial_temp = slice_df['WT_n'].values[0]
                input_vec = np.array(forcing_flat + [initial_temp], dtype=np.float32)
                target_vec = slice_df['WT_predict'].values.astype(np.float32)
                batch_inputs.append(input_vec)
                batch_targets.append(target_vec)
            return np.array(batch_inputs), np.array(batch_targets)

        print("Creating Tensors...")
        train_X, train_y = create_tensors(randRows_Train)
        tune_X, tune_y = create_tensors(randRows_Tune)

        input_dim = train_X.shape[1]
        output_dim = 24
        print(f"Input Dim: {input_dim}, Output: {output_dim}")

        # --- 3. Training ---
        if use_tuning:
            print("Using NetTune...")
            net = NetTune(input_dim, output_dim, loss2=self.physics_loss_tuned, loss2_weight=self.loss2_weight, epochs=self.epochs, lr=self.lr).to(self.DEVICE)
        elif use_v2_net:
            print("Using Net24_v2...")
            net = Net24_v2(input_dim, output_dim, loss2=self.physics_loss_24h_v3, loss2_weight=self.loss2_weight, epochs=self.epochs, lr=self.lr).to(self.DEVICE)
        else:
            print("Using Net24...")
            net = Net24(input_dim, output_dim, loss2=self.physics_loss_24h_v3, loss2_weight=self.loss2_weight, epochs=self.epochs, lr=self.lr).to(self.DEVICE)

        losses = net.fit(train_X, train_y)

        # Plot Loss (Always saved, never interactive)
        self.plotter.line_plot(
            y_data_dict={"Loss": losses}, title="Loss vs Epochs (24h)", y_label="Loss", x_label="Epoch", log_y=True,
            save_path=os.path.join(self.run_save_path, "Loss_Graph.png"), markers=False, show=False
        )

        # --- Evaluate final RMSE ---
        test_X, test_y = create_tensors(randRows_Test)
        rmse_train = self.evaluate_hourly_error(
            net,
            torch.tensor(train_X, dtype=torch.float32).to(self.DEVICE),
            torch.tensor(train_y, dtype=torch.float32).to(self.DEVICE), "Train"
        )
        rmse_test = self.evaluate_hourly_error(
            net,
            torch.tensor(test_X, dtype=torch.float32).to(self.DEVICE),
            torch.tensor(test_y, dtype=torch.float32).to(self.DEVICE), "Test"
        )

        train_rmse_scalar = float(np.mean(rmse_train))
        test_rmse_scalar = float(np.mean(rmse_test))
        print(f"Avg Train RMSE: {train_rmse_scalar:.4f}")
        print(f"Avg Test RMSE:  {test_rmse_scalar:.4f}")

        # Save Model
        model_save_path = os.path.join(self.run_save_path, "model_24h.pt")
        torch.save({'model_state': net.state_dict(), 'norm_stats': self.norm_stats}, model_save_path)
        print("Model saved at:", os.path.abspath(model_save_path))

        # --- Write errors to README ---
        readme_path = os.path.join(self.run_save_path, "README.txt")
        with open(readme_path, 'a') as f:
            f.write(f"\nTrain RMSE (mean over 24h): {np.mean(rmse_train):.6f} C\n")
            f.write(f"Test  RMSE (mean over 24h): {np.mean(rmse_test):.6f} C\n")
            f.write(f"Train RMSE per hour: {np.round(rmse_train, 4).tolist()}\n")
            f.write(f"Test  RMSE per hour: {np.round(rmse_test,  4).tolist()}\n")

        return {
            'model_save_path': model_save_path,
            'train_rmse': train_rmse_scalar,
            'test_rmse': test_rmse_scalar,
            'rmse_per_hour_train': rmse_train.tolist(),
            'rmse_per_hour_test': rmse_test.tolist(),
        }

    def physics_loss_24h_v3(self, model, input_batch):
        # Input Indices: [ALBEDO(0), CLOUD(1), PRECIP(2), RH(3), SWDOWN(4), T2(5), WSPD(6), DISCHARGE(7)] x 24, then WT_n
        min_wt, max_wt = self.norm_stats['WT_n']
        min_p, max_p = self.norm_stats['WT_predict']

        wt_0_norm = input_batch[:, -1]
        current_wt_physics = wt_0_norm * (max_wt - min_wt) + min_wt

        preds_norm = model(input_batch)

        forcing_flat = input_batch[:, :-1]
        batch_size = forcing_flat.shape[0]
        n_vars = len(self.forcing_vars)  # 8
        n_hours = 24

        forcing_reshaped = forcing_flat.view(batch_size, n_vars, n_hours)
        forcing_time_major = forcing_reshaped.permute(0, 2, 1)  # (Batch, 24, 8)

        idx_cloud, idx_rh, idx_swdown, idx_t2, idx_wspd = 1, 3, 4, 5, 6

        def get_denorm_vector(var_idx, var_name):
            val_norm = forcing_time_major[:, :, var_idx]
            min_v, max_v = self.norm_stats[var_name]
            return val_norm * (max_v - min_v) + min_v

        cloud = get_denorm_vector(idx_cloud, "CLOUD")
        rh = get_denorm_vector(idx_rh, "RH")
        swdown = get_denorm_vector(idx_swdown, "SWDOWN")
        t2 = get_denorm_vector(idx_t2, "T2")
        wspd = get_denorm_vector(idx_wspd, "WSPD")

        rh = torch.where(rh > 1.0, rh / 100.0, rh)

        rho_w, c_w, h = 1000.0, 4.184, 1.0
        c_cal_to_ki = 4.1868 / 1000 * 100**2
        dt_step = 1.0 / 24.0

        a1, a2, a3, a4 = 35.0, 4.2, 37.0, 4.6
        b1, b2, b3, b4 = 105.0, 23.0, -73.0, 9.1

        xE = torch.where(cloud < 0.2, (a1 + a2*wspd)*c_cal_to_ki, (a3 + a4*wspd)*c_cal_to_ki)
        E0 = torch.where(cloud < 0.2, (b1 + b2*wspd)*c_cal_to_ki, (b3 + b4*wspd)*c_cal_to_ki)

        er = swdown * 3.6
        Te = t2 + (er - (E0/24.0)) / (xE/24.0)

        es = 610.78 * torch.exp((17.27 * Te) / (Te + 273.3))
        log_arg = torch.clamp(es * rh / 610.78, min=1e-6)
        Te_h = (237.3 * torch.log(log_arg)) / (7.5 * 2.302585 - torch.log(log_arg))

        exponent_term = (xE / (rho_w * c_w * h)) * dt_step
        decade_factor = torch.exp(-exponent_term)

        total_loss = 0
        for k in range(n_hours):
            te_h_k = Te_h[:, k]
            decay_k = decade_factor[:, k]

            next_wt_physics = (current_wt_physics - te_h_k) * decay_k + te_h_k

            wt_phys_norm = (next_wt_physics - min_p) / (max_p - min_p)
            loss_k = torch.mean((preds_norm[:, k] - wt_phys_norm) ** 2)
            total_loss += loss_k

            current_wt_physics = next_wt_physics

        return total_loss / 24.0

    def physics_loss_tuned(self, model, input_batch):
        min_wt, max_wt = self.norm_stats['WT_n']
        min_p, max_p = self.norm_stats['WT_predict']

        wt_0_norm = input_batch[:, -1]
        current_wt_physics = wt_0_norm * (max_wt - min_wt) + min_wt

        preds_norm = model(input_batch)

        forcing_flat = input_batch[:, :-1]
        batch_size = forcing_flat.shape[0]
        n_vars = len(self.forcing_vars)
        n_hours = 24

        forcing_reshaped = forcing_flat.view(batch_size, n_vars, n_hours)
        forcing_time_major = forcing_reshaped.permute(0, 2, 1)

        idx_cloud, idx_rh, idx_swdown, idx_t2, idx_wspd = 1, 3, 4, 5, 6

        def get_denorm_vector(var_idx, var_name):
            val_norm = forcing_time_major[:, :, var_idx]
            min_v, max_v = self.norm_stats[var_name]
            return val_norm * (max_v - min_v) + min_v

        cloud = get_denorm_vector(idx_cloud, "CLOUD")
        rh = get_denorm_vector(idx_rh, "RH")
        swdown = get_denorm_vector(idx_swdown, "SWDOWN")
        t2 = get_denorm_vector(idx_t2, "T2")
        wspd = get_denorm_vector(idx_wspd, "WSPD")

        rh = torch.where(rh > 1.0, rh / 100.0, rh)

        rho_w, c_w, h = 1000.0, 4.184, 1.0
        c_cal_to_ki = 4.1868 / 1000 * 100**2
        dt_step = 1.0 / 24.0

        xE = torch.where(cloud < 0.2, (model.a1 + model.a2*wspd)*c_cal_to_ki, (model.a3 + model.a4*wspd)*c_cal_to_ki)
        E0 = torch.where(cloud < 0.2, (model.b1 + model.b2*wspd)*c_cal_to_ki, (model.b3 + model.b4*wspd)*c_cal_to_ki)

        er = swdown * 3.6
        Te = t2 + (er - (E0/24.0)) / (xE/24.0)
        es = 610.78 * torch.exp((17.27 * Te) / (Te + 273.3))
        log_arg = torch.clamp(es * rh / 610.78, min=1e-6)
        Te_h = (237.3 * torch.log(log_arg)) / (7.5 * 2.302585 - torch.log(log_arg))

        exponent_term = (xE / (rho_w * c_w * h)) * dt_step
        decade_factor = torch.exp(-exponent_term)

        total_loss = 0
        for k in range(n_hours):
            te_h_k = Te_h[:, k]
            decay_k = decade_factor[:, k]

            next_wt_physics = (current_wt_physics - te_h_k) * decay_k + te_h_k

            wt_phys_norm = (next_wt_physics - min_p) / (max_p - min_p)
            loss_k = torch.mean((preds_norm[:, k] - wt_phys_norm) ** 2)
            total_loss += loss_k

            current_wt_physics = next_wt_physics

        return total_loss / 24.0


