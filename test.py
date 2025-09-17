
import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import importlib
from collections import defaultdict
from itertools import product
from tqdm import tqdm
from torch.utils.data import DataLoader
from data import WidebandDoADataset
from Waveform import Waveform
from model import model_dict
from loss import AngleMSE, AngleMseNan
from utils import suppress_stdout, sanitize_for_json
from datetime import datetime
import json
import re
from typing import Optional, Tuple, Dict, List, Any
from scipy.signal import find_peaks
import math
from asf_sbl import ASF_SBL

def parse_model_info(dir_name: str) -> Optional[Tuple[str, str]]:
    """
    Parses a directory name like 'CNN_seed123_with_tanh' and returns:
    ('CNN', 'CNN_with_tanh').
    """
    parts = re.split(r'_seed\d+_', dir_name)
    if len(parts) == 2:
        init_name = parts[0]
        unique_grouping_key = "_".join(p for p in parts if p)
        return init_name, unique_grouping_key
    else:
        print(f"Warning: Could not parse directory name '{dir_name}' to find a seed pattern. Skipping.")
        return None

def get_model_instance(model_name: str, N_sensors, K_doa=9):
    model = model_dict.get(model_name)
    if model is None:
        available_models = ", ".join(model_dict.keys())
        raise ValueError(f"Model '{model_name}' not found. Please give me one of: {available_models}")
    else:
        model = model(N_sensors, K_doa)
        return model
    
def run_evaluation(model, base_config, sweep_config, test_datapoints, batch_size, device, sig=0):
    """
    Runs evaluation and averages results over dataset seeds defined in sweep_config.
    """
    model.eval()
    accumulator = defaultdict(lambda: defaultdict(list))
    
    param_names = [p['name'] for p in sweep_config]
    param_values = [p['values'] for p in sweep_config]
    sweep_combinations = list(product(*param_values))
    
    conditional_func = lambda x: torch.nn.functional.tanh(x) * np.pi/2 if sig == 1 else x

    print(f"Starting evaluation across {len(sweep_combinations)} scenarios...")
    with torch.no_grad():
        for combo in tqdm(sweep_combinations, desc="Testing Scenarios"):
            scenario_config = base_config.copy()
            scenario_config['N_datapoints_per_src'] = test_datapoints
            
            combo_dict = dict(zip(param_names, combo))
            for name, value in combo_dict.items():
                if name == 'snr_dB_range':
                    scenario_config[name] = [value, value + 0.3]
                elif name == 'num_sources':
                    scenario_config[name] = [value]
                    if not 'min_sep' in param_names:
                        scenario_config['min_sep'] = [base_config['min_sep'][0]]
                elif name == 'bandwidth':
                    if 'waveform_configs' in scenario_config and scenario_config['waveform_configs']:
                        scenario_config['waveform_configs'][0]['params']['min_bandwidth'] = value
                        scenario_config['waveform_configs'][0]['params']['max_bandwidth'] = value
                    else:
                        print("Warning: 'bandwidth' sweep parameter found, but no 'waveform_configs' in BASE_DATASET_CONFIG.")
                elif name == 'min_sep':
                    scenario_config['min_sep'] = [value]
                else:
                    scenario_config[name] = value

            curve_key_parts = [
                f"{p['name'].split('_')[0]}={combo_dict[p['name']]}" 
                for p in sweep_config if p.get('is_curve', False)
            ]
            curve_key = ", ".join(curve_key_parts)
            
            x_axis_param = next(p for p in sweep_config if p.get('is_x_axis', False))
            x_axis_val = combo_dict[x_axis_param['name']]
            
            with suppress_stdout():
                dataset = WidebandDoADataset(**scenario_config)
            data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
            
            batch_mses = []
            for y, l, src in data_loader:
                # --- MODIFIED: Handle ASF_SBL's unique interface ---
                if isinstance(model, ASF_SBL):
                    num_src = combo_dict['num_sources']
                    if not 'min_sep' in param_names:
                        min_sep_rad = base_config['min_sep'][0]
                    else:
                        min_sep_rad = combo_dict['min_sep']
                    # We only need the second return value (angles) for the MSE calculation
                    _, angles_pred = model(y.to(device), K=num_src, min_user_separation_rad=min_sep_rad)
                else:
                    # Standard logic for other models
                    angles_pred = conditional_func(model(y.to(device)))

                mse = AngleMseNan(angles_pred, l.to(device), src).cpu().numpy()
                batch_mses.append(mse)

            final_mse = np.mean(batch_mses)
            accumulator[curve_key][x_axis_val].append(final_mse)

    results = defaultdict(list)
    print("Averaging results over dataset seeds...")
    for curve_key, x_map in accumulator.items():
        for x_val, mse_list in x_map.items():
            mean_mse = np.mean(mse_list)
            results[curve_key].append((x_val, mean_mse))
    
    for key in results:
        results[key].sort(key=lambda x: x[0])
        
    return results


def plot_results(all_results, sweep_config, plot_together):
    
    x_axis_info = next((p for p in sweep_config if p.get('is_x_axis')), None)
    if not x_axis_info: raise ValueError("SWEEP_CONFIG must contain 'is_x_axis': True")
    x_label = x_axis_info['name'].replace('_', ' ').title()
    subplot_param = next((p for p in sweep_config if p['name'] == 'num_sources'), None)
    if not subplot_param: raise ValueError("SWEEP_CONFIG must contain 'num_sources'")
    subplot_values = subplot_param['values']
    num_subplots, subplot_map = len(subplot_values), {v: i for i, v in enumerate(subplot_values)}
    
    fig, axes = plt.subplots(num_subplots, 1, figsize=(12, 6 * num_subplots), sharex=True, squeeze=False)
    axes = axes.flatten()
    fig.suptitle("Averaged Model Performance Comparison" if plot_together else "Averaged Performance", fontsize=16)
    
    model_colors = plt.cm.viridis(np.linspace(0, 1, len(all_results)))
    
    for i, (model_name, results) in enumerate(all_results.items()):
        for curve_label, points in results.items():
            if not points: continue
            num_src_str = re.search(r'num=(\d+)', curve_label)
            if not num_src_str: continue
            num_src_val = int(num_src_str.group(1))
            ax_idx = subplot_map.get(num_src_val)
            if ax_idx is None: continue
            ax = axes[ax_idx]
            x_vals, y_vals = zip(*points)
            label = model_name if plot_together else curve_label
            ax.plot(x_vals, y_vals, marker='o', markersize=4, color=model_colors[i], label=label)

    for i, num_src_val in enumerate(subplot_values):
        ax = axes[i]
        ax.set_title(f'{num_src_val} Source(s)')
        ax.set_ylabel("Angle MSE (radians²)")
        ax.set_yscale('log')
        ax.grid(True, which="both", linestyle='--')
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys())
        
    axes[-1].set_xlabel(x_label)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Modular test script for angle estimation models.")
    parser.add_argument("--model-paths", nargs='*', default=[], help="List of paths to model directories (each containing a best_model.pt file).")
    parser.add_argument("--test-asfsbl", action='store_true', help="Flag to instantiate and test the ASF_SBL model.") # <-- NEW FLAG
    parser.add_argument("--test-datapoints", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--plot-together", action='store_true')
    parser.add_argument("--save-dir", type=str, default=None)
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {device}")

    if args.save_dir: 
        os.makedirs(args.save_dir, exist_ok=True)

    BASE_DATASET_CONFIG = {
        'mode': 'test', 'N_snapshot_per_subband': 32, 'N_subbands': 32, 'N_sensors': 10, 
        'L_taps': 32, 'd': 0.06, 'f_sample': 2e9, 'f_center': 2.5e9, 
        'angle_rad_range': [-np.pi/6,np.pi/6], 'snr_dB_range': [10, 10], 'min_sep': [np.pi/60], 'pow_noise': 1e-3,
        'time_series_only': 0,'generate_on_the_fly': 1, 'device': 'cpu', 'save_dataset': False,
        'waveform_configs': [{'type': 'shifted_gaussian', 'params': {'min_bandwidth': 400e6, 'max_bandwidth': 700e6}}]
    }

    SWEEP_CONFIG = [
        {'name':'snr_dB_range', 'values': [i for i in range(-20,20,4)], 'is_x_axis': True},
        #{'name': 'min_sep', 'values': [np.pi/360,np.pi/180,np.pi/120,np.pi/90,np.pi/60,np.pi/45,np.pi/30], 'is_x_axis': True},
        {'name': 'num_sources', 'values': [1, 3, 5, 9], 'is_curve': True},
        {'name': 'seed', 'values': [100000000,200000000,300000000]}
    ]
    
    all_model_results = {}
    
    for model_dir in args.model_paths:
        try:
            dir_name = os.path.basename(os.path.normpath(model_dir))
            parsed_info = parse_model_info(dir_name)
            if not parsed_info: continue
            
            init_name, grouping_key = parsed_info
            sig = 1 if "sigmoid" in dir_name or "tanh" in dir_name else 0
            
            # Set data config based on model name
            temp_config = BASE_DATASET_CONFIG.copy()
            temp_config['time_series_only'] = 1 if "NarrowBand" in init_name else 0
            
            print(f"\n--- Loading Model: '{grouping_key}' (from dir: {dir_name}) ---")
            model = get_model_instance(init_name, temp_config['N_sensors'])
            weights_path = os.path.join(model_dir, "best_model.pt")
            model.load_state_dict(torch.load(weights_path, map_location=device))
            model.to(device)
            
            results = run_evaluation(model, temp_config, SWEEP_CONFIG, args.test_datapoints, args.batch_size, device, sig)
            all_model_results[grouping_key] = results

            if args.save_dir:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_filename = f"results_{dir_name}_{timestamp}_bandwidth.json"
                output_path = os.path.join(args.save_dir, output_filename)
                
                data_to_save = {
                    "model_init_name": init_name,
                    "model_grouping_key": grouping_key,
                    "model_directory": model_dir,
                    "timestamp_utc": datetime.now().isoformat(),
                    "base_config": sanitize_for_json(BASE_DATASET_CONFIG),
                    "sweep_config": sanitize_for_json(SWEEP_CONFIG),
                    "results_averaged_over_dataset_seeds": sanitize_for_json(results)
                }
                
                with open(output_path, 'w') as f:
                    json.dump(data_to_save, f, indent=4)
                print(f"Saved individual results to {output_path}")

        except Exception as e:
            print(f"\nCould not test model from directory '{model_dir}'. Error: {e}\n")
            continue

    if args.test_asfsbl:
        print("\n--- Testing ASF_SBL Model ---")
        try:
            asfsbl_config = BASE_DATASET_CONFIG.copy()
            asfsbl_config['time_series_only'] = 0 # ASF-SBL requires frequency domain data
            
            angle_deg_range = (np.rad2deg(asfsbl_config['angle_rad_range'][0]),
                               np.rad2deg(asfsbl_config['angle_rad_range'][1]))
            
            asfsbl_model = ASF_SBL(
                n_sensors=asfsbl_config['N_sensors'],
                n_subbands=asfsbl_config['N_subbands'],
                d=asfsbl_config['d'],
                f_sample=asfsbl_config['f_sample'],
                f_center=asfsbl_config['f_center'],
                angle_range=angle_deg_range,
                grid_spacing=1,
                T_max=80,
                err_threshold=1e-3
            ).to(device)
            
            results = run_evaluation(asfsbl_model, asfsbl_config, SWEEP_CONFIG, args.test_datapoints, args.batch_size, device)
            all_model_results["ASF_SBL"] = results

            if args.save_dir:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_filename = f"results_ asf_{timestamp}.json"
                output_path = os.path.join(args.save_dir, output_filename)
                
                data_to_save = {
                    "model_init_name": "asf_sbl",
                    "model_grouping_key": "ASF_SBL",
                    "timestamp_utc": datetime.now().isoformat(),
                    "base_config": sanitize_for_json(BASE_DATASET_CONFIG),
                    "sweep_config": sanitize_for_json(SWEEP_CONFIG),
                    "results_averaged_over_dataset_seeds": sanitize_for_json(results)
                }
                
                with open(output_path, 'w') as f:
                    json.dump(data_to_save, f, indent=4)
                print(f"Saved individual results to {output_path}")

        except Exception as e:
            print(f"\nCould not test ASF_SBL model. Error: {e}\n")
            
    if not all_model_results:
        print("No models were successfully tested. Exiting.")
        return
    
    plot_results(all_model_results, SWEEP_CONFIG, args.plot_together)

if __name__ == "__main__":
    main()