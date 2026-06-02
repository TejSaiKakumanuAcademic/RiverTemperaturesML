"""
rivertemp.engine.engine_24h

Author: Tej Sai Kakumanu
Affiliation: University of Massachusetts Dartmouth
Date: 2026-06-02

Description:
This script contains the core runtime logic for evaluating pre-trained 24-hour 
river temperature models. It handles loading model states, processing rolling 
windows of data, computing physical baselines (EQUATIONS), and generating the 
stitched forecasting plots and CSV outputs.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import torch

from rivertemp.core.network import Net24, NetTune
from rivertemp.core.numerical_model import WaterTemperatureModel

torch.set_grad_enabled(True)

DEFAULT_PREDICTION_HOURS = 24
FORCING_VARS = ["ALBEDO", "CLOUD", "PRECIP", "RH", "SWDOWN", "T2", "WSPD", "DISCHARGE"]
EQUATIONS_STD_PARAMS = {
    'a1': 35.0, 'a2': 4.2, 'a3': 37.0, 'a4': 4.6,
    'b1': 105.0, 'b2': 23.0, 'b3': -73.0, 'b4': 9.1
}

def get_valid_chains(df, total_hours=24, start_date=None):
    if 'DATE_OBJ' not in df.columns:
        try: df['DATE_OBJ'] = pd.to_datetime(df['DATE'], format='%Y-%m-%d_%H')
        except: df['DATE_OBJ'] = pd.to_datetime(df['DATE'])

    dates_full = df['DATE_OBJ']
    n_blocks_needed = total_hours // 24

    if start_date:
        try: t_target = pd.to_datetime(start_date, format='%Y-%m-%d_%H')
        except: t_target = pd.to_datetime(start_date)

        mask = dates_full >= t_target
        if not mask.any(): return []
            
        i = mask.idxmax()
        if i > len(df) - total_hours: return []
            
        d_start = dates_full.iloc[i]
        d_end = dates_full.iloc[i + total_hours - 1]
        delta_hours = (d_end - d_start).total_seconds() / 3600.0

        if np.isclose(delta_hours, total_hours - 1):
            block_slice = dates_full.iloc[i: i + total_hours]
            diffs = block_slice.diff().iloc[1:]
            diffs_hours = diffs.dt.total_seconds() / 3600.0
            
            if np.all(np.isclose(diffs_hours, 1.0)):
                chunked_chain = [i + (b * 24) for b in range(n_blocks_needed)]
                return [chunked_chain]
        return []

    chains = []
    i = 0
    while i <= len(df) - total_hours:
        d_start = dates_full.iloc[i]
        d_end = dates_full.iloc[i + total_hours - 1]
        delta_hours = (d_end - d_start).total_seconds() / 3600.0

        if np.isclose(delta_hours, total_hours - 1):
            block_slice = dates_full.iloc[i: i + total_hours]
            diffs = block_slice.diff().iloc[1:]
            diffs_hours = diffs.dt.total_seconds() / 3600.0

            if np.all(np.isclose(diffs_hours, 1.0)):
                chunked_chain = [i + (b * 24) for b in range(n_blocks_needed)]
                chains.append(chunked_chain)
                i += 24
                continue
        i += 1
    return chains

def predict_stitched_nn(m_path, df, total_hours, start_date=None):
    if not m_path or not os.path.exists(m_path): return [], []
    
    checkpoint = torch.load(m_path, map_location='cpu', weights_only=False)
    sd = checkpoint['model_state']
    norm_stats = checkpoint['norm_stats']
    
    df_norm = df.copy()
    for v in norm_stats:
        if v in df.columns:
            mn, mx = norm_stats[v]
            df_norm[v] = (df[v].values - mn)/(mx - mn)
            
    chains = get_valid_chains(df_norm, total_hours, start_date=start_date)
    if len(chains) == 0: return [], []
    
    input_dim = len(FORCING_VARS) * 24 + 1
    if 'a1' in sd: net = NetTune(input_dim, 24)
    else: net = Net24(input_dim, 24)
    net.load_state_dict(sd)
    net.eval()
    
    target_indices = chains[0]
    out_idx = []; out_val = []
    last_val = None
    for start_idx in target_indices:
        slice_df = df_norm.iloc[start_idx : start_idx + 24]
        if last_val is None:
            init_norm = slice_df['WT_n'].values[0]
        else:
            mn_in, mx_in = norm_stats['WT_n']
            init_norm = (last_val - mn_in)/(mx_in - mn_in)
            
        flat = []
        for v in FORCING_VARS: flat.extend(slice_df[v].values)
        inp = torch.tensor(np.array(flat + [init_norm]), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad(): out_norm = net(inp).numpy().flatten()
        
        mn_out, mx_out = norm_stats['WT_predict']
        denorm = out_norm * (mx_out - mn_out) + mn_out
        out_idx.extend(range(start_idx, start_idx+24))
        out_val.extend(denorm)
        last_val = denorm[-1]
        
    return np.array(out_idx), np.array(out_val)

def plot_stitched_predictions_24h(data_file, dates_list, df, indices_dict, preds_dict,
                                  output_dir=".", save_suffix="", requested_hours=96):
    import os
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    from matplotlib.ticker import MultipleLocator

    river_id = os.path.basename(data_file).replace(".dat", "")
    save_path = os.path.join(output_dir, f"Forecast_{river_id}_Stitched_{save_suffix}.png")
    csv_path = os.path.join(output_dir, f"Predictions_{river_id}_Stitched_{save_suffix}.csv")

    if len(dates_list) == 0:
        return save_path
        
    obs_hour0 = df['WT_n'].iloc[0]

    obs_subset = df['WT_predict'].values[:requested_hours]
    true_vals_with_obs = np.insert(obs_subset, 0, obs_hour0)
    hours_range = range(0, len(true_vals_with_obs))

    plt.figure(figsize=(12, 6), facecolor='white')
    ax = plt.gca()
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_edgecolor('black'); spine.set_linewidth(1.0)

    plt.scatter(hours_range, true_vals_with_obs, color='red', label='Observations', s=15, zorder=5)

    colors = {
        'MLP': 'green', 'PINN': 'cyan', 'PINN_Tuned': 'blue',
        'EQUATIONS': 'black', 'EQUATIONS_Tuned': 'magenta'
    }

    res_df = pd.DataFrame({'Date': dates_list[:requested_hours], 'Observed': obs_subset})

    for model_key, preds in preds_dict.items():
        if preds is not None:
            preds_trunc = preds[:requested_hours]
            plot_preds = np.insert(preds_trunc, 0, obs_hour0)
            
            ls = '--' if 'EQUATIONS' in model_key else '-'
            plt.plot(hours_range, plot_preds, color=colors.get(model_key, 'blue'), 
                     linewidth=2, linestyle=ls, label=f'{model_key}', alpha=0.8, zorder=4)
            res_df[f'{model_key}_Predicted'] = preds_trunc

    ticks = np.arange(0, requested_hours + 1, 24)
    if requested_hours not in ticks: ticks = np.append(ticks, requested_hours)
    ax.set_xticks(ticks)
    ax.xaxis.set_minor_locator(MultipleLocator(6))

    plt.title(f"{river_id} - Stitched_{requested_hours}h", fontsize=14)
    plt.xlabel("Time [h]", fontsize=12)
    plt.ylabel("Water Temperature [°C]", fontsize=12)
    plt.legend(frameon=True, fancybox=True, framealpha=0.9, facecolor='white', edgecolor='gray')
    plt.grid(True, which='both', linestyle='--', alpha=0.5, color='gray')
    plt.tight_layout()
    plt.xlim(0, max(1, requested_hours))

    plt.savefig(save_path, dpi=300)
    plt.close()
    
    res_df.to_csv(csv_path, index=False)
    print(f"Saved plot: {save_path}")
    print(f"Saved predictions CSV: {csv_path}")
    return save_path

def run_24h_analysis(
    data_file,
    model_type,
    model_path,
    output_dir,
    start_date=None,
    requested_hours=24,
):
    river_id = os.path.basename(data_file)
    print(f"\nProcessing River: {river_id}")

    padded_hours = requested_hours
    if requested_hours % 24 != 0:
        padded_hours = ((requested_hours + 23) // 24) * 24
        print(f"\n[Warning] Model requires 24h intervals. Padding {requested_hours}h to {padded_hours}h internally, but outputs will be truncated.")

    df = pd.read_csv(data_file, sep=r'\s+', skiprows=[1])
    if 'DATE_OBJ' not in df.columns:
        try: df['DATE_OBJ'] = pd.to_datetime(df['DATE'], format='%Y-%m-%d-%H')
        except ValueError:
            try: df['DATE_OBJ'] = pd.to_datetime(df['DATE'], format='%Y-%m-%d_%H')
            except Exception: df['DATE_OBJ'] = pd.to_datetime(df['DATE'])

    equations_obj = WaterTemperatureModel(input_file=data_file, output_file="dummy.csv")
    has_obs = 'WT_n' in df.columns and not df['WT_n'].isnull().all()
    
    indices_dict = {}
    preds_dict = {}
    rmse_results = {}

    print(f"\nEvaluating {model_type}...")
    
    if "EQUATIONS" in model_type:
        params = EQUATIONS_STD_PARAMS if "Tuned" not in model_type else None
        if model_type == "EQUATIONS_Tuned":
            print("Note: Tuned EQUATIONS requires parameter file support which is not fully integrated in simplified mode yet. Using Std Params.")
            params = EQUATIONS_STD_PARAMS

        chains = get_valid_chains(df, padded_hours, start_date=start_date)
        if len(chains) > 0:
            start_idx = chains[0][0]
            arrays = equations_obj.predict(params, n_hours=padded_hours, start_indices=[start_idx], mode='stitched', return_format='arrays')
            if arrays:
                indices_dict[model_type], preds_dict[model_type] = arrays[0], arrays[1]
        
        if has_obs:
            rmse_results[f'univ_{model_type}'] = equations_obj.calculate_universal_rmse(params, stride=24, window=24)
            
    else: # Neural Networks
        if not model_path or not os.path.exists(model_path):
            print(f"Error: Model path {model_path} does not exist.")
            return {}

        indices, preds = predict_stitched_nn(model_path, df, padded_hours, start_date=start_date)
        if len(indices) > 0:
            indices_dict[model_type] = indices
            preds_dict[model_type] = preds
            start_idx = indices[0]

        # Simplified universal RMSE: we just won't compute universal RMSE for the network if it's too complex, or we can just say N/A
        # since it's an evaluation score and the user just wants prediction plots.
        if has_obs and len(preds) > 0:
            obs = df['WT_predict'].values[indices]
            rmse = np.sqrt(np.mean((preds - obs)**2))
            rmse_results[f'stitched_rmse_{model_type}'] = rmse

    if len(preds_dict.get(model_type, [])) > 0:
        start_idx = indices_dict[model_type][0]
        dates_list = df['DATE_OBJ'].dt.strftime('%Y-%m-%d %H:%M:%S').values[start_idx : start_idx + padded_hours]
        plot_stitched_predictions_24h(
            data_file, dates_list, df.iloc[start_idx:], indices_dict, preds_dict,
            output_dir=output_dir, save_suffix=f"{requested_hours}h", requested_hours=requested_hours
        )
    else:
        print("Could not generate plots. Missing valid start index or predictions.")

    if rmse_results:
        summary_csv = os.path.join(output_dir, "timeseries_24h_summary.csv")
        flat_dict = {"Model": model_type, "Requested_Hours": requested_hours}
        for k,v in rmse_results.items(): flat_dict[k] = v
        
        res_df = pd.DataFrame([flat_dict])
        if os.path.exists(summary_csv): res_df.to_csv(summary_csv, mode='a', header=False, index=False)
        else: res_df.to_csv(summary_csv, index=False)

    return rmse_results
