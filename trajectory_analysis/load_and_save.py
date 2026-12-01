#%% Load packages
import os

import numpy as np
import pandas as pd
import scipy as sp
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from itertools import combinations

from post_processing_functions import load_xml, count_stationary_traj, fill_gaps_linear, slice_time_window

def compact_letter_display(group_names, reject_lookup, group_means):
    ordered_names = sorted(group_names, key=lambda name: group_means[name], reverse=True)
    name_to_index = {name: idx for idx, name in enumerate(ordered_names)}
    nonsig_pairs = {
        tuple(sorted((name_to_index[a], name_to_index[b])))
        for a, b in combinations(ordered_names, 2)
        if not reject_lookup[frozenset((a, b))]
    }

    universe = set(range(len(ordered_names))) | nonsig_pairs
    candidate_subsets = []

    for subset_size in range(1, len(ordered_names) + 1):
        for subset in combinations(range(len(ordered_names)), subset_size):
            if all(tuple(sorted(pair)) in nonsig_pairs for pair in combinations(subset, 2)):
                cover: set[object] = set(subset)
                cover.update({tuple(sorted(pair)) for pair in combinations(subset, 2)})
                candidate_subsets.append((subset, cover))

    candidate_subsets.sort(key=lambda item: (-len(item[1]), len(item[0]), item[0]))

    best_solution = None

    def search(covered, chosen):
        nonlocal best_solution
        if best_solution is not None and len(chosen) >= len(best_solution):
            return
        if covered == universe:
            best_solution = list(chosen)
            return

        target = next(iter(universe - covered))
        for subset, cover in candidate_subsets:
            if target in cover:
                search(covered | cover, chosen + [subset])

    search(set(), [])

    letters = {}
    for idx, name in enumerate(ordered_names):
        letters[name] = ""

    if best_solution is None:
        return {name: "a" for name in group_names}

    alphabet = [chr(ord('a') + i) for i in range(26)]
    for letter_idx, subset in enumerate(best_solution):
        letter = alphabet[letter_idx]
        for idx in subset:
            letters[ordered_names[idx]] += letter

    return letters


def tukey_posthoc(group_names, group_values):
    combined_values = np.concatenate([np.asarray(values) for values in group_values])
    combined_labels = np.concatenate([
        np.repeat(name, len(values))
        for name, values in zip(group_names, group_values)
    ])

    tukey = pairwise_tukeyhsd(combined_values, combined_labels, alpha=0.05)

    reject_lookup = {}
    pvalue_lookup = {}
    for row in tukey.summary().data[1:]:
        group_a, group_b, meandiff, p_adj, lower, upper, reject = row
        key = frozenset((group_a, group_b))
        reject_lookup[key] = bool(reject)
        pvalue_lookup[key] = float(p_adj)

    group_means = {
        name: float(np.mean(values))
        for name, values in zip(group_names, group_values)
    }
    letters = compact_letter_display(group_names, reject_lookup, group_means)

    summary_rows = []
    for row in tukey.summary().data[1:]:
        group_a, group_b, meandiff, p_adj, lower, upper, reject = row
        summary_rows.append({
            'group1': group_a,
            'group2': group_b,
            'meandiff': meandiff,
            'p_adj': p_adj,
            'lower': lower,
            'upper': upper,
            'reject': reject,
        })

    return group_means, letters, pd.DataFrame(summary_rows)

#%% Define measurement, paths and scale
# measurement = 'Artemia_0805'
measurement = 'BarnacleLarvae_2102'
# measurement = 'Cladocerans_2605'

# Folder with the tracking data: <path_to_tracking_data>/<measurement>/tracking_results/<treatment><tank>.xml
path_to_tracking_data = "TrackingData"
path_to_tracking_results = os.path.join(path_to_tracking_data, measurement, 'tracking_results')
path_to_save_scaledtraj = os.path.join(path_to_tracking_data, measurement, 'trajectories_scaled')
os.makedirs(path_to_save_scaledtraj, exist_ok=True)

### Video dimensions and recording settings per measurement, used to calculate the scale
if measurement == 'Artemia_0805':
    h_cropped_pxl, w_cropped_pxl = 1280, 853  # cropped video [pxl]
    w_raw_pxl, h_raw_pxl = 853, 1280  # raw video [pxl]; vertical videos, width is the smaller dimension
    w_raw_mm = 70.6 # Width of the raw video [mm]
    binning = 1 # binning factor in post processing
    time_start = 150  # Start time [frames]
    time_end =  10000 # End time [frames], max = 684
    min_frames = 30  # Minimum number of frames to keep a trajectory
    tanks = ['1', '2', '3']

elif measurement == 'BarnacleLarvae_2102':
    h_cropped_pxl, w_cropped_pxl = 630, 930  # cropped video [pxl]
    w_raw_pxl, h_raw_pxl = 3648, 5472  # raw video [pxl]; vertical videos, width is the smaller dimension
    w_raw_mm = 110 # Width of the raw video [mm]
    binning = 4 # binning factor in post processing
    time_start = 0  # Start time [frames]
    time_end =  10000 # End time [frames], max = 1041
    min_frames = 30  # Minimum number of frames to keep a trajectory
    tanks = ['1', '2', '3']

elif measurement == 'Cladocerans_2605':
    h_cropped_pxl, w_cropped_pxl = 533, 549  # cropped video [pxl]
    h_raw_pxl, w_raw_pxl = 2256, 2256  # raw video [pxl]
    w_raw_mm = 90.6 # Width of the raw video [mm]
    binning = 4 # binning factor in post processing
    time_start = 0  # Start time [frames]
    time_end =  10000 # End time [frames], max = 684
    min_frames = 30  # Minimum number of frames to keep a trajectory
    tanks = ['1', '2', '3', '4', '5'] # number of replicates

else:
    raise ValueError("Measurement not recognized.")

scale = w_raw_mm / w_raw_pxl  # scale in mm/pxl (equivalent to mm per binned pixel)
scale = scale * binning # adjust scale for binning factor

# Set parameters for cleaning up the data
# Minimum movement in mm to consider a trajectory non-stationary [mm]
min_movement = 0.3 # [mm]

# Movement to consider something an artifact
artifact_treshold = 0.0001 #[mm]

frame_rate = 10  # frames per second for conversion to mm/s

# Preprocessing can cover the full recording while the final statistics can
# be computed on a narrower analysis window chosen later.
analysis_time_start = time_start
analysis_time_end = time_end

treatments = ['calm', 'moderate', 'rough', 'control']

#############################
## Load all data per frame ##
#############################

dfs=[None]*len(treatments)
organisms_per_tank = []

for i, treatment in enumerate(treatments):
    data_perframe = []

    for tank in tanks:
        print(f"\rProcessing {treatment} {tank} ...", end='\r', flush=True)
        
        # define path to xml file
        path_xml = os.path.join(path_to_tracking_results, treatment + tank + ".xml")           
        df_tank = load_xml(path_xml)   
        
        # Number of organisms in the tank at t=0. The camera sees half of the tank,
        # so the total number of organisms is double the number of visible ones.
        organisms_tank = len(df_tank[df_tank['t'] == 0])*2
        organisms_per_tank.append(organisms_tank)
        
        # Scale x and y positions [pxls -> mm]
        df_tank['x'] = df_tank['x'].astype(float) * scale
        df_tank['y'] = (h_cropped_pxl - df_tank['y'].astype(float) - 1) * scale    
        
        # 1. Load and scale full data 
        df_tank = df_tank.sort_values(['particle', 't']).reset_index(drop=True)

        # 2. Compute dx/dy on full trajectory
        df_tank['dt'] = df_tank.groupby('particle')['t'].diff()
        df_tank['dx'] = df_tank.groupby('particle')['x'].diff() / df_tank['dt'] * frame_rate
        df_tank['dy'] = df_tank.groupby('particle')['y'].diff() / df_tank['dt'] * frame_rate

        # Drop rows with NaN values in dx, dy, dt (first entry of each trajectory and any trajectories with only one spot)
        df_tank = df_tank.dropna(subset=['dx', 'dy', 'dt']).reset_index(drop=True)
        
        # 3. Filter time window
        if treatment != 'control':  # For control treatment, keep full time window for analysis
            df_tank = slice_time_window(df_tank, time_start, time_end)
        
        df_tank = df_tank.reset_index(drop=True)
        
        # 4. remove artifacts
        x_diff = df_tank.groupby('particle', sort=False)['x'].diff().abs()
        y_diff = df_tank.groupby('particle', sort=False)['y'].diff().abs()
        df_tank = df_tank[(x_diff >= artifact_treshold) & (y_diff >= artifact_treshold)]
                
        ### 5. Fill gaps in trajectories ###
        df_tank = fill_gaps_linear(df_tank, verbose = False)

        # Calculate orientation and speed
        df_tank['orientation'] = np.arctan2(df_tank['dy'], df_tank['dx']) #[radians]
        df_tank['orientation_degrees'] = np.degrees(df_tank['orientation']) #[degrees]
        df_tank['speed'] = np.sqrt(df_tank['dx'] ** 2 + df_tank['dy'] ** 2) #[mm/s]  
        
        ### Clean data by removing particles based on criteria
        # 2. Remove stationary trajectories
        stat_ids = count_stationary_traj(df_tank, threshold=min_movement)
        if stat_ids:
            df_tank = df_tank[~df_tank['particle'].isin(stat_ids)].reset_index(drop=True)

        df_tank['tank'] = int(tank)  # Add tank number as integer column

        # 4. Remove short trajectories
        df_tank['nSpots'] = df_tank.groupby('particle')['t'].transform('count')
        df_tank = df_tank[df_tank['nSpots'] >= min_frames].reset_index(drop=True)

        data_perframe.append(df_tank) # Dataframe after processing with all trajectories per frame
        
    dfs[i] = pd.concat(data_perframe, ignore_index=True)


# Save scaled and processed data into pickle files for plotting scripts    
for i, df in enumerate(dfs):
    df.to_pickle(os.path.join(path_to_save_scaledtraj, f'traj_{treatments[i]}_scaled.pkl'))

# calculate shortest measurement to set maximum end time for analysis
min_end_time = float('inf')
for df in dfs[:-1]:  # Exclude control treatment which has full time window
    for tank in tanks:
        end_time = df[df['tank'] == int(tank)]['t'].max()
        if end_time < min_end_time:
            min_end_time = end_time

if analysis_time_end > min_end_time:
    # print(f"Warning: analysis_time_end ({analysis_time_end} frames) is greater than the maximum time available in the data ({min_end_time} frames). Setting analysis_time_end to {min_end_time} frames.")
    analysis_time_end = min_end_time

#%% Print statistics
# Calculate per-frame means for ANOVA later
df_calm_perframe = slice_time_window(dfs[0], analysis_time_start, analysis_time_end)
df_moderate_perframe = slice_time_window(dfs[1], analysis_time_start, analysis_time_end)
df_rough_perframe = slice_time_window(dfs[2], analysis_time_start, analysis_time_end)
df_control_perframe = slice_time_window(dfs[3], 0, analysis_time_end)

calm_means_perframe = [np.mean(df_calm_perframe['dy'][df_calm_perframe['tank'] == int(tank)]) for tank in tanks]
moderate_means_perframe = [np.mean(df_moderate_perframe['dy'][df_moderate_perframe['tank'] == int(tank)]) for tank in tanks]
rough_means_perframe = [np.mean(df_rough_perframe['dy'][df_rough_perframe['tank'] == int(tank)]) for tank in tanks]
control_means_perframe = [np.mean(df_control_perframe['dy'][df_control_perframe['tank'] == int(tank)]) for tank in tanks]    

# Calculate means and 95% CI for each treatment
means_perframe = [np.mean(calm_means_perframe), np.mean(moderate_means_perframe), np.mean(rough_means_perframe), np.mean(control_means_perframe)]
STD_perframe = [np.std(calm_means_perframe, ddof=1), np.std(moderate_means_perframe, ddof=1), np.std(rough_means_perframe, ddof=1), np.std(control_means_perframe, ddof=1)]
n_replicates = len(tanks)
SE_perframe = [STD_perframe[i] / np.sqrt(n_replicates) for i in range(len(treatments))]
t_critical = sp.stats.t.ppf(0.975, df=n_replicates - 1)
CI95_perframe = [SE_perframe[i] * t_critical for i in range(len(treatments))]

# Calculate circular variance (V) of the swimming direction for each tank, weighted by speed
# (1 - mean resultant length, 0 = all in the same direction, 1 = uniformly spread)
def V(df_tank):
    df_tank = df_tank.dropna(subset=['orientation', 'speed'])
    angles = df_tank['orientation'].values
    weights = df_tank['speed'].values
    R = np.abs(np.sum(weights * np.exp(1j * angles))) / np.sum(weights)
    return 1 - R

calm_V_perframe = [V(df_calm_perframe[df_calm_perframe['tank'] == int(tank)]) for tank in tanks]
moderate_V_perframe = [V(df_moderate_perframe[df_moderate_perframe['tank'] == int(tank)]) for tank in tanks]
rough_V_perframe = [V(df_rough_perframe[df_rough_perframe['tank'] == int(tank)]) for tank in tanks]
control_V_perframe = [V(df_control_perframe[df_control_perframe['tank'] == int(tank)]) for tank in tanks]

mean_V_perframe = [np.mean(calm_V_perframe), np.mean(moderate_V_perframe), np.mean(rough_V_perframe), np.mean(control_V_perframe)]
STD_V_perframe = [np.std(calm_V_perframe, ddof=1), np.std(moderate_V_perframe, ddof=1), np.std(rough_V_perframe, ddof=1), np.std(control_V_perframe, ddof=1)]
SE_V_perframe = [STD_V_perframe[i] / np.sqrt(n_replicates) for i in range(len(treatments))]
CI95_V_perframe = [SE_V_perframe[i] * t_critical for i in range(len(treatments))]

# ANOVA: per-tank mean dy across calm, moderate, rough
f_stat_perframe, p_value_perframe = sp.stats.f_oneway(calm_means_perframe, moderate_means_perframe, rough_means_perframe)
f_stat_V_perframe, p_value_V_perframe = sp.stats.f_oneway(calm_V_perframe, moderate_V_perframe, rough_V_perframe)

# Print results
# print(f"=== Statistical results for {measurement} ===")
# print(f"\nCalculated per frame ")
# print metadata used to obtain these result
print(f"\n=== Statistical results for {measurement} ===")
print(f"Analysis window: {analysis_time_start} to {analysis_time_end} frames")
print(f"Artifact threshold: {artifact_treshold:.4f} mm / {artifact_treshold/scale:.4f} pxls")
print(f"Minimum movement to consider non-stationary: {min_movement:.2f} mm / {min_movement/scale:.2f} pxls")
print(f"Minimum trajectory length: {min_frames} frames / {min_frames/frame_rate:.1f} seconds")

# Print results
print(f"\n=== ANOVA results for {measurement} ===")
print(f"P-value dy: {p_value_perframe:.4f}")
print(f"P-value V: {p_value_V_perframe:.4f}")

# Tukey's HSD only on calm, moderate and rough (the control is not part of the comparison)
group_means_perframe, letters_perframe, tukey_table_perframe = tukey_posthoc(
    treatments[:3],
    [calm_means_perframe, moderate_means_perframe, rough_means_perframe],
)

group_means_V_perframe, letters_V_perframe, tukey_table_V_perframe = tukey_posthoc(
    treatments[:3],
    [calm_V_perframe, moderate_V_perframe, rough_V_perframe],
)

print("\n=== Mean dy and speed weighted circular variance V (per frame), mean ± SE over the tanks ===")
for i, treatment in enumerate(treatments):
    # print(f"{treatment.capitalize()}: Mean dy = {means_perframe[i]:.2f} ± {CI95_perframe[i]:.2f} mm/s  [{letters_perframe[treatment]}], V = {mean_V_perframe[i]:.2f} ± {CI95_V_perframe[i]:.2f}")
    letters_dy = letters_perframe.get(treatment, '-')     # control has no letter (not in the Tukey test)
    letters_V = letters_V_perframe.get(treatment, '-')
    print(f"{treatment.capitalize()}: Mean dy = {means_perframe[i]:.2f} ± {SE_perframe[i]:.2f} mm/s  [{letters_dy}], V = {mean_V_perframe[i]:.3f} ± {SE_V_perframe[i]:.3f}  [{letters_V}]")

print(f"mean number of organisms per tank: {np.mean(organisms_per_tank):.1f} ± {np.std(organisms_per_tank, ddof=1):.1f}")
    
# print("\n=== replicates: ===")
# print(f"Still:")
# for tank in tanks:
#     print(f"Tank {tank}: {calm_means_perframe[int(tank)-1]:.3f} mm/s")
    
# print(f"Breeze:")
# for tank in tanks:
#     print(f"Tank {tank}: {moderate_means_perframe[int(tank)-1]:.3f} mm/s")
    
# print(f"Stormy:")
# for tank in tanks:
#     print(f"Tank {tank}: {rough_means_perframe[int(tank)-1]:.3f} mm/s")
    
# print(f"Control:")
# for tank in tanks:
#     print(f"Tank {tank}: {control_means_perframe[int(tank)-1]:.3f} mm/s")

# %%
