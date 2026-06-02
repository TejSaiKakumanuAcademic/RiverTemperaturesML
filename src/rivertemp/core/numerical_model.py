"""
rivertemp.core.numerical_model

Author: Tej Sai Kakumanu
Affiliation: University of Massachusetts Dartmouth
Date: 2026-06-02

Description:
This script houses the pure physics-based equations used to predict river water 
temperature changes based on surface heat fluxes. It computes shortwave radiation, 
longwave radiation, sensible heat, and latent heat fluxes. This acts as both a 
standalone baseline model (EQUATIONS) and the physical constraint engine for PINNs.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Migration note: Changed relative import from '.FigureManager' -> '.figure_manager'
# to match new filename convention. No logic changed.
try:
    from .figure_manager import Plotter
except ImportError:
    try:
        from figure_manager import Plotter
    except ImportError:
        class Plotter:
            def __init__(self): pass
            def line_plot(self, **kwargs): print("Plotter not found, skipping plot.")

class WaterTemperatureModel:
    """
    A unified, vectorized numerical model for river water temperature prediction.
    Refactored from formulaTestMultiHour.py to consolidate multiple prediction methods.
    """

    def __init__(self, input_file, output_file="calculated_temperatures.csv", depth=1.0):
        """
        Initializes the model.

        Args:
            input_file (str): Path to the input .dat file.
            output_file (str): Path for output CSV.
            depth (float): Water depth in meters.
        """
        self.input_file = input_file
        self.output_file = output_file
        self.depth = depth
        self.df = None
        self.results_df = None
        self.plotter = Plotter()

    def load_data(self):
        """Loads and preprocesses the data if not already loaded."""
        if self.df is None:
            try:
                self.df = pd.read_csv(self.input_file, sep=r'\s+', skiprows=[1])
            except Exception as e:
                print(f"Error loading data: {e}")
                return None
                
            if 'DATE_OBJ' not in self.df.columns:
                try:
                    self.df['DATE_OBJ'] = pd.to_datetime(self.df['DATE'], format='%Y-%m-%d-%H')
                except ValueError:
                    try:
                        self.df['DATE_OBJ'] = pd.to_datetime(self.df['DATE'], format='%Y-%m-%d_%H')
                    except Exception:
                        self.df['DATE_OBJ'] = pd.to_datetime(self.df['DATE'])
            
            if 'RH' in self.df.columns:
                 rh_vals = self.df['RH'].values
                 self.df['RH'] = np.where(rh_vals > 1.0, rh_vals / 100.0, rh_vals)

        return self.df

    def predict(self, 
                params=None, 
                n_hours=24, 
                start_indices=None, 
                mode='stitched', 
                return_format='rmse_list',
                num_samples=None,
                seed=42):
        """
        Universal prediction method for the Equations.
        
        Args:
            params (dict): Dictionary of parameters (a1-a4, b1-b4). If None, uses defaults.
            n_hours (int): Prediction horizon (e.g., 24, 96).
            start_indices (list/array): Specific indices to start predictions from.
                If None and num_samples is None, runs on the ENTIRE dataset sequentially.
                If None and num_samples is Set, generates random valid indices.
            mode (str): 'stitched' (feedback loop, T_t+1 uses T_t_pred) or 'one_step' (T_t+1 uses T_t_obs).
            return_format (str): 
                'rmse_list' -> returns list of RMSE per hour (for n_hours).
                'full_df' -> returns DataFrame with results.
                'arrays' -> returns (indices, predictions) flat arrays.
                'rmse_scalar' -> returns single avg RMSE.
            num_samples (int): Number of random samples to draw if start_indices is None.
            seed (int): Random seed for sampling.
            
        Returns:
            Varies based on return_format.
        """
        # 1. Load Data
        df = self.load_data()
        if df is None: return None
        n_total = len(df)
        
        # 2. Physics Constants
        rho_w = 1000.0
        h = self.depth
        C_cal_to_Ki = 4.1868 / 1000.0 * 100.0 ** 2
        C_w = 4.184
        dt_step = 1.0 / 24.0
        
        # 3. Parameter Setup
        if params is None:
            p = {
                'a1': 35.0, 'a2': 4.2, 'a3': 37.0, 'a4': 4.6,
                'b1': 105.0, 'b2': 23.0, 'b3': -73.0, 'b4': 9.1
            }
        else:
            p = params

        # 4. Resolve Indices
        if start_indices is None:
            max_idx = n_total - n_hours
            if num_samples is not None:
                np.random.seed(seed)
                valid_max = max(1, max_idx)
                if num_samples > valid_max: num_samples = valid_max
                start_indices = np.random.choice(range(valid_max), size=num_samples, replace=False)
                start_indices.sort()
            else:
                start_indices = [0]
                n_hours = n_total 
        
        start_indices = np.array(start_indices)
        
        # Filter invalid indices
        start_indices = start_indices[start_indices <= (n_total - n_hours)]
        if len(start_indices) == 0:
            print("No valid start indices found.")
            return None
        
        n_samples = len(start_indices)
        
        # 5. Pre-calculate Physics Terms (Vectorized for ENTIRE DF)
        cloud = df['CLOUD'].values
        wspd = df['WSPD'].values
        swdown = df['SWDOWN'].values
        t2 = df['T2'].values
        rh = df['RH'].values  # Already normalized in load_data
        
        mask_low = cloud < 0.2
        mask_high = ~mask_low
        
        E0 = np.zeros(n_total)
        xE = np.zeros(n_total)
        
        E0[mask_low] = (p['b1'] + p['b2'] * wspd[mask_low]) * C_cal_to_Ki
        xE[mask_low] = (p['a1'] + p['a2'] * wspd[mask_low]) * C_cal_to_Ki
        
        E0[mask_high] = (p['b3'] + p['b4'] * wspd[mask_high]) * C_cal_to_Ki
        xE[mask_high] = (p['a3'] + p['a4'] * wspd[mask_high]) * C_cal_to_Ki
        
        er = swdown * 3.6
        xE_safe = np.where(xE == 0, 1e-6, xE)
        Te = t2 + (er - E0 / 24.0) / (xE_safe / 24.0)
        
        es = 610.78 * np.exp((17.27 * Te) / (Te + 273.3))
        val = es * rh / 610.78
        val_safe = np.maximum(val, 1e-9)  # Avoid log(0)
        
        log_val = np.log(val_safe)
        log_10 = np.log(10.0)
        numerator = 237.3 * log_val
        denominator = 7.5 * log_10 - log_val
        Te_h = numerator / denominator
        
        exp_term = np.exp(-(xE / (rho_w * C_w * h)) * dt_step)
        
        # 6. Execute Prediction Loop (Vectorized across samples)
        all_preds = np.zeros((n_samples, n_hours))
        all_obs = np.zeros((n_samples, n_hours))
        
        current_temp = df['WT_n'].values[start_indices]  # Shape (n_samples,)
        
        wt_predict_col = df['WT_predict'].values
        wt_n_col = df['WT_n'].values  # for one-step mode usage
        
        for k in range(n_hours):
            curr_indices = start_indices + k 
            
            te_h_step = Te_h[curr_indices]
            exp_step = exp_term[curr_indices]
            
            next_temp = (current_temp - te_h_step) * exp_step + te_h_step
            
            all_preds[:, k] = next_temp
            all_obs[:, k] = wt_predict_col[curr_indices]
            
            if mode == 'stitched':
                current_temp = next_temp
            else:
                # One-Step: Reset to Ground Truth for next iteration
                next_indices = curr_indices + 1
                if k < n_hours - 1:
                     current_temp = wt_n_col[next_indices]
        
        # 7. Format Outputs
        if return_format == 'rmse_list':
            sq_diff = (all_preds - all_obs) ** 2
            mse_per_hour = np.mean(sq_diff, axis=0)
            rmse_per_hour = np.sqrt(mse_per_hour)
            return rmse_per_hour.tolist()
            
        elif return_format == 'rmse_scalar':
             sq_diff = (all_preds - all_obs) ** 2
             total_mse = np.mean(sq_diff)
             return np.sqrt(total_mse)
             
        elif return_format == 'arrays':
            flat_preds = all_preds.flatten()
            indices_mat = np.tile(np.arange(n_hours), (n_samples, 1)) + start_indices[:, None]
            return indices_mat.flatten(), flat_preds
            
        elif return_format == 'full_df':
            flat_preds = all_preds.flatten()
            flat_diffs = np.abs(flat_preds - all_obs.flatten())
            
            indices_mat = np.tile(np.arange(n_hours), (n_samples, 1)) + start_indices[:, None]
            flat_indices = indices_mat.flatten()
            
            steps_mat = np.tile(np.arange(1, n_hours + 1), (n_samples, 1))
            flat_steps = steps_mat.flatten()
            sample_id_mat = np.tile(start_indices, (n_hours, 1)).T
            flat_sample_ids = sample_id_mat.flatten()
            
            res_df = df.iloc[flat_indices].copy()
            res_df['WT_Calculated'] = flat_preds
            res_df['Difference'] = flat_diffs
            res_df['Step_Hour'] = flat_steps
            res_df['Sample_Start_Idx'] = flat_sample_ids
            res_df['WT_Predict'] = res_df['WT_predict']
            
            self.results_df = res_df
            
            if self.output_file:
                res_df.to_csv(self.output_file, index=False)
                
            return res_df
            
        else:
            raise ValueError(f"Unknown return_format: {return_format}")


    def evaluate_rmse_on_set(self, params, start_indices, duration, mode='one_step'):
        """Calculates RMSE on a specific set of indices (like a Test Set)."""
        arrays = self.predict(params, n_hours=duration, start_indices=start_indices, mode=mode, return_format='arrays')
        if arrays is None: return np.nan
        idx_flat, pred_flat = arrays
        
        wt_predict = self.df['WT_predict'].values
        
        valid_mask = idx_flat < len(wt_predict)
        idx_valid = idx_flat[valid_mask]
        pred_valid = pred_flat[valid_mask]
        obs_valid = wt_predict[idx_valid]
        
        mse = np.mean((pred_valid - obs_valid)**2)
        return np.sqrt(mse)

    def calculate_universal_rmse(self, params, stride=1, window=96):
        """Calculates Average RMSE across a sliding window over the entire dataset."""
        n_total = len(self.df) if self.df is not None else len(self.load_data())
        
        valid_starts = list(range(0, n_total - window, stride))
        
        total_rmse = self.predict(
             params=params,
             n_hours=window,
             start_indices=valid_starts,
             mode='stitched',
             return_format='rmse_scalar'
        )
        return total_rmse
