#%%

#%matplotlib widget
#%matplotlib inline
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

#%% Define the functions
def read_data(filename):
    # Takes filename and returns wavelength vector (wl), Intensity vector (I) and title which contains light regime
    dat_pd = pd.read_csv(filename, header=None)
    dat_np = np.array([list(map(float, row[0].split())) for row in dat_pd.values[13:1058]])
    wl = dat_np[:, 0]
    I = dat_np[:, 1]
    title = dat_pd.iloc[12, 0].split()[-1] + ' ' + dat_pd.iloc[13, 0].split()[-1]
    return [wl, I, title]

def E_to_umol(E, wl):
    """
    Convert energy flux from µJ s^-1 m^-2 to photon flux in µmol s^-1 m^-2.

    Parameters:
    E: Energy flux in µJ s^-1 m^-2 (array or scalar).
    wl: Wavelength in nm (array or scalar).

    Returns:
    float: Photon flux in µmol s^-1 m^-2.
    """
    # Constants
    h = 6.626e-34  # Planck's constant, J*s
    c = 3.00e8      # Speed of light, m/s
    avogadro = 6.022e23  # Avogadro's number, mol^-1

    # Calculate energy per photon (J/photon)
    E_photon = h * c / (wl * 1e-9)

    # Calculate photon flux (photons/s/m^2)
    flux = (E*1e-6) / E_photon

    # Convert photon flux to µmol (photons -> µmol)
    flux_umol = flux / avogadro * 1e6

    return flux_umol

# Load LIME moon spectrum
lime = pd.read_csv("LIME_lunar_irradiance.csv", skiprows=19)  # line 20 holds the column names, data from 350 nm

lime.columns = ["Wavelength", "Irradiance", "Uncertainty"]

#%% Read data test
wl= read_data('LEDmatrix_spectraldata/calm.txt')[0]
wlmin = 300 #min(wl)
wlmax = 750 #max(wl)
imin = np.abs(wl-wlmin).argmin()
imax = np.abs(wl-wlmax).argmin()
wl = wl[imin:imax]

bin_width = wl[1] - wl[0]  # assuming uniform bin width

# Load lunar spectrum
lime_vis = lime[(lime["Wavelength"] >= wlmin) & (lime["Wavelength"] <= wlmax)]

wl_lunar = lime_vis["Wavelength"].values
E_lunar = lime_vis["Irradiance"].values * 1e6 # convert from W m^-2 nm^-1 to µW m^-2 nm^-1
uncertainty_lunar = lime_vis["Uncertainty"].values * 1e6 # convert from W m^-2 nm^-1 to µW m^-2 nm^-1

# read measurements
calm = read_data('LEDmatrix_spectraldata/calm.txt')[1][imin:imax]
rough = read_data('LEDmatrix_spectraldata/rough.txt')[1][imin:imax]
moderate = read_data('LEDmatrix_spectraldata/moderate.txt')[1][imin:imax]
black = read_data('LEDmatrix_spectraldata/black.txt')[1][imin:imax]

# read calibration file
cal_pd = pd.read_csv('LEDmatrix_spectraldata/calibration.txt', header=None)
cal_np = np.array([list(map(float, row[0].split())) for row in cal_pd.values[8:1053]])
cal = cal_np[imin:imax,1] # calibration factor [µJ/count] (column 0 is wavelength)

# Process measurements (subtract bkg (black), use calibration file, divide by 3 since measurement took 3 seconds)
t_int = 3.0 # integration time [s]
d_collector = 3900e-6 # diameter of the input optic used for calibration [m] (see calibration.txt)
A_collector = np.pi * (d_collector / 2)**2 # collection area of the input optic [m^2]
dl = np.gradient(wl) # pixel width [nm]

# Calculate background subtracted counts
calm_counts = (calm - black)
rough_counts = (rough - black)
moderate_counts = (moderate - black)

colors = sns.color_palette("Blues", 4)[1:]

# %% Plot spectra
plt.plot(wl, calm_counts, label = 'calm', color=colors[0])
plt.plot(wl, moderate_counts, label = 'moderate', color=colors[1])
plt.plot(wl, rough_counts, label = 'rough', color=colors[2])
plt.xlabel("Wavelength [nm]", fontsize=18)
plt.ylabel("Counts (background subtracted)", fontsize=18)
plt.grid(True)
plt.legend()
plt.tick_params(axis='both', labelsize=12)
plt.xlim(wlmin, wlmax)

# %% Calculate total light intensity

# convert counts to spectral irradiance (µW m^-2 nm^-1): E = counts * cal / (t * A * dλ)
E_calm = calm_counts * cal / (t_int * A_collector * dl)
E_rough = rough_counts * cal / (t_int * A_collector * dl)
E_moderate = moderate_counts * cal / (t_int * A_collector * dl)

# convert to PPFD (µmol m^-2 s^-1)
calm_spec_PPDF = E_to_umol(E_calm, wl)
rough_spec_PPDF = E_to_umol(E_rough, wl)
moderate_spec_PPDF = E_to_umol(E_moderate, wl)

# Calculate total light intensity by integrating the PPFD spectra over the wavelength range
I_calm_PPDF = np.trapezoid(calm_spec_PPDF, x=wl)
I_moderate_PPDF = np.trapezoid(moderate_spec_PPDF, x=wl)
I_rough_PPDF = np.trapezoid(rough_spec_PPDF, x=wl)

# Calculate total light intensity by integrating the energy flux spectra over the wavelength range
wl_min_zooplanton = 350
wl_max_zooplanton = 600

# Apply moving average to smooth the spectra for plotting
window_size = 5  # Adjust the window size as needed
E_calm_smooth = np.convolve(E_calm, np.ones(window_size)/window_size, mode='same')
E_moderate_smooth = np.convolve(E_moderate, np.ones(window_size)/window_size, mode='same')
E_rough_smooth = np.convolve(E_rough, np.ones(window_size)/window_size, mode='same')
E_lunar_smooth = np.convolve(E_lunar, np.ones(window_size)/window_size, mode='same')

# Calculate intensity for the zooplankton relevant range
I_calm_E = np.trapezoid(E_calm[(wl >= wl_min_zooplanton) & (wl <= wl_max_zooplanton)], x=wl[(wl >= wl_min_zooplanton) & (wl <= wl_max_zooplanton)])
I_moderate_E = np.trapezoid(E_moderate[(wl >= wl_min_zooplanton) & (wl <= wl_max_zooplanton)], x=wl[(wl >= wl_min_zooplanton) & (wl <= wl_max_zooplanton)])
I_rough_E = np.trapezoid(E_rough[(wl >= wl_min_zooplanton) & (wl <= wl_max_zooplanton)], x=wl[(wl >= wl_min_zooplanton) & (wl <= wl_max_zooplanton)])
I_lunar_E = np.trapezoid(E_lunar[(wl_lunar >= wl_min_zooplanton) & (wl_lunar <= wl_max_zooplanton)], x=wl_lunar[(wl_lunar >= wl_min_zooplanton) & (wl_lunar <= wl_max_zooplanton)])

### Plot the spectra with the zooplankton relevant range highlighted
plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.size"] = 10

plt.figure(figsize=(7, 4)) # page width (~17.8 cm)

# Measured spectra
plt.plot(wl, E_calm_smooth, color=colors[0], linewidth=1, alpha=1, label=fr"Calm")
plt.plot(wl, E_moderate_smooth, color=colors[1], linewidth=1, alpha=1, label=fr"Moderate")
plt.plot(wl, E_rough_smooth, color=colors[2], linewidth=1, alpha=1, label=fr"Rough")
plt.plot(wl_lunar, E_lunar_smooth, color='k', linewidth=1, alpha=1, label=fr"Lunar")

# plot rectangle for zooplankton relevant range
plt.axvspan(wl_min_zooplanton, wl_max_zooplanton, color='grey', alpha=0.1, label=fr"zooplankton range")

plt.xlabel("Wavelength [nm]", fontsize=10)
plt.ylabel("Spectral Irradiance [µW m$^{-2}$ nm$^{-1}$]", fontsize=10) # plain text so all glyphs are Arial
plt.xlim(350, 700)
plt.ylim(-0.1 * max(E_calm.max(), E_moderate.max(), E_rough.max(), E_lunar.max()), 1.1 * max(E_calm.max(), E_moderate.max(), E_rough.max(), E_lunar.max()))
plt.grid(True, alpha=0.3)
plt.tick_params(axis='both', labelsize=10)
# legend above the axes so it does not cover the data
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=5, fontsize=10, frameon=False)
plt.tight_layout()
plt.savefig("LEDmatrix_spectraldata/spectral_intensity.png", dpi=1200, bbox_inches="tight")
plt.savefig("LEDmatrix_spectraldata/spectral_intensity.svg", bbox_inches="tight")
plt.show()

print(f"Total light intensity in the zooplankton relevant range ({wl_min_zooplanton}-{wl_max_zooplanton} nm):\n",
      f"Calm: {I_calm_E*1e-3:.2f} mW/m2\n",
      f"Moderate: {I_moderate_E*1e-3:.2f} mW/m2\n",
      f"Rough: {I_rough_E*1e-3:.2f} mW/m2\n",
      f"Lunar: {I_lunar_E*1e-3:.2f} mW/m2")

