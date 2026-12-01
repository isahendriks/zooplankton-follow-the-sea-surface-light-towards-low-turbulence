# Zooplankton follow the sea surface light towards low turbulence

By Isabel Hendriks, Harshith Bachimanchi, Luisa Jaeger Marques, Bence Gergácz, Daniel Midtvedt, Lars Arneborg, Giovanni Volpe, and Erik Selander*

This repository contains the analysis scripts, simulation code and light-control scripts for the article [article link].

## Description
Sea surface roughness distorts the light field that zooplankton experience from above. In this study, we simulated calm, moderate and rough sea surface light regimes with an LED matrix in the laboratory, tracked the swimming of three zooplankton species (Brine schrimp larvae, barnacle larvae and water fleas) under each regime, and compared the observed behaviour with field ADCP backscatter data and with kinematic simulations of plankton swimming in turbulence.

The repository is organised in four parts:

- **Simulated light regimes**: Arduino scripts that drive the LED matrix, and analysis of the measured spectra of each regime.
- **Trajectory analysis**: Post-processing of the tracked trajectories and the statistics and figures of the swimming behaviour per species.
- **Kinematic simulations**: A 2D turbulence model coupled with a swimming model based on the measured behaviour.
- **ADCP data analysis**: Detection of vertical migration in field ADCP backscatter data and its relation to weather and wave conditions.

## Usage
### Simulated light regimes
The [simulated_light_regimes](simulated_light_regimes) folder contains:

1. [arduino_control_scripts](simulated_light_regimes/arduino_control_scripts) with one Arduino sketch per light regime ([calm.ino](simulated_light_regimes/arduino_control_scripts/calm/calm.ino), [moderate.ino](simulated_light_regimes/arduino_control_scripts/moderate/moderate.ino) and [rough.ino](simulated_light_regimes/arduino_control_scripts/rough/rough.ino)). The sketches run on a 32×32 RGB LED matrix panel and require the [Adafruit RGB Matrix Panel](https://github.com/adafruit/RGB-matrix-Panel) library. More information on how to use this can be found [here](https://learn.adafruit.com/32x16-32x32-rgb-led-matrix/library)

2. [analyse_spectal_data.py](simulated_light_regimes/analyse_spectal_data.py) converts the measured spectra of the LED matrix to photon flux (µmol s⁻¹ m⁻²) and illuminance (lux), compares them with lunar irradiance, and generates **figure S3** of the paper.

### Trajectory analysis
The [trajectory_analysis](trajectory_analysis) folder contains:

1. [post_processing_functions.py](trajectory_analysis/post_processing_functions.py) with helper functions to load tracking results (.xml) and videos, remove stationary trajectories and fill gaps in trajectories.

2. [load_and_save.py](trajectory_analysis/load_and_save.py) loads the tracking results of one measurement, scales the trajectories to physical units, computes the swimming statistics with Tukey HSD tests between light regimes, and saves the scaled trajectories as .pkl files.

3. [plot_full_per_species.py](trajectory_analysis/plot_full_per_species.py) uses the scaled trajectories to plot the vertical velocity distributions and polar histograms of the swimming direction per species and light regime, and generates **figure 2, S4 and S5** of the paper.

### Kinematic simulations
The [kinematic_simulations](kinematic_simulations) folder contains:

1. [turbulence_model.py](kinematic_simulations/turbulence_model.py) defines a kinematic simulation of 2D isotropic turbulence, with a velocity field built from random Fourier modes that follow the Kolmogorov energy spectrum.

2. [swimming_behavior.py](kinematic_simulations/swimming_behavior.py) builds an empirical turning kernel from the measured trajectories to simulate realistic plankton swimming.

3. [coupled_simulation.py](kinematic_simulations/coupled_simulation.py) couples the two models, simulates plankton swimming at a range of turbulent dissipation rates, and computes the same trajectory statistics as the trajectory analysis, so that simulated and measured values can be compared directly. The script generates **figure 3** of the paper.

### ADCP data analysis
[ADCP_data_analysis_and_plot.py](ADCP_data_analysis_and_plot.py) loads ADCP backscatter data, detects ascent and descent transitions, estimates the slopes around them, joins them with weather and wave data, and generates **figure 4** of the paper.

## Data
The data used in the article are available [here](https://lunduniversityo365-my.sharepoint.com/my?id=%2Fpersonal%2Fis5046he%5Flu%5Fse%2FDocuments%2FDocuments%2Fpoint%20light%20source%2FData&viewid=ab4bed0c%2D745f%2D4207%2Db029%2D4f6b155ff2a0&share=cgptjl9ZVjXOS7sVxMiPrgCYEgUD8QQ3Emn62rYkJPSlUh8gMA). The scripts expect the following input files:

- **Simulated light regimes**: the spectra in `LEDmatrix_spectraldata/` (`still.txt`, `breeze.txt`, `stormy.txt`, `black.txt`, `calibration.txt`), `CIE_sle_photopic.csv` and `LIME_lunar_irradiance.csv`.
- **Trajectory analysis**: per measurement, the tracking results (.xml) in `tracking_results/` and the videos in `cropped_videos/`. Set `path_to_tracking_data` and `measurement` at the top of each script.
- **Kinematic simulations**: the scaled trajectories (`traj_<condition>_scaled.pkl`) in `data/<measurement>/`.
- **ADCP data analysis**: `Trubadur_ADCP_beam5_m30sec.mat`, `r_weather.csv` and `w_truba.csv` in the same folder as the script.

## Requirements
The Python scripts were run with Python 3.11 and require `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `statsmodels`, `opencv-python`, `imageio`, `av` and `tqdm`:

```
pip install numpy pandas scipy matplotlib seaborn statsmodels opencv-python imageio av tqdm
```

## Citation
If you use this code for your research, please cite our paper:

## Funding
This work was supported by the ERC-CoG project MAPEI sponsored by the European Commission (Horizon 2020, Project No. 101001267), the Knut and Alice Wallenberg Foundation (Grant No. 2019.0079), the Göran Gustafsson Foundation for Research in Natural Sciences and Medicine (2043 Prize in Physics) and the Swedish Research Council (VR, Grant No. 2026-01779 and Grant No. 2025-06098). 
