'''
This is the code for lab 6 Proxy Simulated Models using Coral Proxy Data and in situ logger data from Magnetic Island, Great Barrier Reef
Follow code notes to replicate
'''

'''
Step 0: upload packages, empty python lists for holding columns from csv, raw data csv, and packages
'''
import os
import csv
import numpy as np
import matplotlib.pyplot as plt

#Locate the folder where this Python script is saved
folder_path = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(folder_path, "magnetic_island_paired_corals.csv")

#setting a random seed, that way every time we do a random "draw" like in our original wildfire lab, it stays reproducible
np.random.seed(67)

# Define empty lists BEFORE opening the file
dates = []
years = []
months = []
t_dec = []
gfb_srca = []
nel_srca = []
gfb_mm = []
nel_mm = []
gfb_dtr = []
nel_dtr = []

#here, we get to learn how to use and manipulate previously provided data
#opening the given csv file and reading each column
#row 1 becomes column keys automatically
with open(csv_path, mode="r", newline="") as file:
    reader = csv.DictReader(file)
    #print the header row so you can verify  exact column names
    print("Column Titles:", reader.fieldnames)

    for row in reader:
        dates.append(row["Date"])
        years.append(int(row["Date"].split("-")[0]))
        months.append(int(row["Month"]))
        t_dec.append(float(row["Year_Dec"]))
        gfb_srca.append(float(row["GFB_SrCa"]))
        nel_srca.append(float(row["NEL_SrCa"]))
        gfb_mm.append(float(row["GFB_MM"]))
        nel_mm.append(float(row["NEL_MM"]))
        gfb_dtr.append(float(row["GFB_DTR"]))
        nel_dtr.append(float(row["NEL_DTR"]))

#let us now convert these lists into Numpy arrays 
years = np.array(years)
months = np.array(months)
t_dec = np.array(t_dec)
gfb_srca_raw = np.array(gfb_srca)
nel_srca_raw = np.array(nel_srca)
gfb_mm_raw   = np.array(gfb_mm)
nel_mm_raw   = np.array(nel_mm)
gfb_dtr_raw  = np.array(gfb_dtr)
nel_dtr_raw  = np.array(nel_dtr)

#lets see the time interval (# months) our loaded data covers cumulatively
print("Loaded", len(t_dec), "months of data successfully")

'''
------------------------------------------
STEP 0A: Valid masks without NaNs and mean centered anomalies
------------------------------------------
'''
#joint valid masks: Where only Sr/Ca, MM, and DTR values are all present
valid_gfb = np.isfinite(gfb_srca_raw) & np.isfinite(gfb_mm_raw) & np.isfinite(gfb_dtr_raw)
valid_nel = np.isfinite(nel_srca_raw) & np.isfinite(nel_mm_raw) & np.isfinite(nel_dtr_raw)

def make_anomalies(raw_array, valid_mask):
    '''
    Subtracting mean of valid months so anomalies average to 0
    Inputs: raw array of time series
    Outputs: mean centered time series
    '''
    return raw_array - np.mean(raw_array[valid_mask])

#computing the anomalies of all my data numpy arrays
gfb_srca = make_anomalies(gfb_srca_raw, valid_gfb)
gfb_mm   = make_anomalies(gfb_mm_raw, valid_gfb)
gfb_dtr  = make_anomalies(gfb_dtr_raw, valid_gfb)

nel_srca = make_anomalies(nel_srca_raw, valid_nel)
nel_mm   = make_anomalies(nel_mm_raw, valid_nel)
nel_dtr  = make_anomalies(nel_dtr_raw, valid_nel)

'''
--------------------------------------------------------
STEP 0B: General Function for 3-month extrema (summer and winter)
--------------------------------------------------------
'''
def get_annual_malleable_extremes(series_1d, years, months, t_dec, invert=False): #3 month extreme function
    """
    Southern Hemisphere (Magnetic Island) malleable 3-month seasonal extremes:
      - Summer window: Nov-Dec of year y through Jan-Apr of year y+1
      - Winter window: May-Oct of year y
    Set invert=True for Sr/Ca (lowest = warmest summer, highest = coldest winter).
    Set invert=False for MM and DTR (highest = warmest summer, lowest = coldest winter).
    """
    n = len(series_1d)
    rolling_3mo = np.full(n, np.nan)

    # Centered 3-month rolling average
    for t in range(n):
        window = series_1d[max(0, t - 1) : min(n, t + 2)]
        if np.sum(np.isfinite(window)) >= 2:
            rolling_3mo[t] = np.nanmean(window)

    # Extract annual summer peak and winter trough for 1996-2012 record
    season_years = list(range(1996, 2012))
    summer_vals, summer_times = [], []
    winter_vals, winter_times = [], []

    for y in season_years:
        # Austral Summer: Nov-Dec of year y OR Jan-Apr of year y+1
        sum_mask = ((years == y) & (months >= 11)) | ((years == y + 1) & (months <= 4))
        # Austral Winter: May-Oct of year y
        win_mask = (years == y) & (months >= 5) & (months <= 10)

        # Summer Peak
        if np.all(np.isnan(rolling_3mo[sum_mask])):
            summer_vals.append(np.nan)
            summer_times.append(np.nan)
        else:
            idx = np.nanargmin(rolling_3mo[sum_mask]) if invert else np.nanargmax(rolling_3mo[sum_mask])
            summer_vals.append(rolling_3mo[sum_mask][idx])
            summer_times.append(t_dec[sum_mask][idx])

        # Winter Trough
        if np.all(np.isnan(rolling_3mo[win_mask])):
            winter_vals.append(np.nan)
            winter_times.append(np.nan)
        else:
            idx = np.nanargmax(rolling_3mo[win_mask]) if invert else np.nanargmin(rolling_3mo[win_mask])
            winter_vals.append(rolling_3mo[win_mask][idx])
            winter_times.append(t_dec[win_mask][idx])

    return (
        np.array(summer_vals),
        np.array(summer_times),
        np.array(winter_vals),
        np.array(winter_times),
    )

def enforce_joint_season_eligibility(gfb_season_vals, nel_season_vals): #a function that ensures both bays have data for a 3-mo season interpreted
    """
    Exclude any season where valid 3-month windows are absent in EITHER bay
    so missing data cannot create artificial peak reversals.
    """
    both_valid = np.isfinite(gfb_season_vals) & np.isfinite(nel_season_vals)
    gfb_clean = np.where(both_valid, gfb_season_vals, np.nan)
    nel_clean = np.where(both_valid, nel_season_vals, np.nan)
    return gfb_clean, nel_clean


'''
--------------------------------------------------------
STEP 0C: Applying function to Raw Sr/Ca, anoms, MM, and DTR
--------------------------------------------------------
'''
'''
In order:
gfb sr/ca raw summer, winter
nel sr/ca raw summer, winter
gfb sr/ca anoms summer, winter
nel sr/ca anoms summer, winter
gfb mm summer, winter
nel mm summer, winter
gfb dtr summer, winter
nel dtr summer, winter

then ensuring both bays have real data for each 3-mo season each year with enforce_joint_season_eligibility
'''
#Extract 3-month malleable extremes for each bay
gfb_srca_raw_sum, _, gfb_srca_raw_win, _ = get_annual_malleable_extremes(gfb_srca_raw, years, months, t_dec, invert=True)
nel_srca_raw_sum, _, nel_srca_raw_win, _ = get_annual_malleable_extremes(nel_srca_raw, years, months, t_dec, invert=True)
gfb_srca_sum, gfb_srca_sum_t, gfb_srca_win, gfb_srca_win_t = get_annual_malleable_extremes(gfb_srca, years, months, t_dec, invert=True)
nel_srca_sum, nel_srca_sum_t, nel_srca_win, nel_srca_win_t = get_annual_malleable_extremes(nel_srca, years, months, t_dec, invert=True)
gfb_mm_sum, _, gfb_mm_win, _ = get_annual_malleable_extremes(gfb_mm, years, months, t_dec, invert=False)
nel_mm_sum, _, nel_mm_win, _ = get_annual_malleable_extremes(nel_mm, years, months, t_dec, invert=False)
gfb_dtr_sum, _, gfb_dtr_win, _ = get_annual_malleable_extremes(gfb_dtr, years, months, t_dec, invert=False)
nel_dtr_sum, _, nel_dtr_win, _ = get_annual_malleable_extremes(nel_dtr, years, months, t_dec, invert=False)

#Enforce joint season eligibility right heree
gfb_srca_raw_sum, nel_srca_raw_sum = enforce_joint_season_eligibility(gfb_srca_raw_sum, nel_srca_raw_sum)
gfb_srca_raw_win, nel_srca_raw_win = enforce_joint_season_eligibility(gfb_srca_raw_win, nel_srca_raw_win)
gfb_srca_sum, nel_srca_sum = enforce_joint_season_eligibility(gfb_srca_sum, nel_srca_sum)
gfb_srca_win, nel_srca_win = enforce_joint_season_eligibility(gfb_srca_win, nel_srca_win)
gfb_mm_sum, nel_mm_sum     = enforce_joint_season_eligibility(gfb_mm_sum, nel_mm_sum)
gfb_mm_win, nel_mm_win     = enforce_joint_season_eligibility(gfb_mm_win, nel_mm_win)
gfb_dtr_sum, nel_dtr_sum   = enforce_joint_season_eligibility(gfb_dtr_sum, nel_dtr_sum)
gfb_dtr_win, nel_dtr_win   = enforce_joint_season_eligibility(gfb_dtr_win, nel_dtr_win)

'''
---------------------------------------------------------------------------------------------------------------------------------------------------------------------
STEP 0D: Code checking: calc the Sr/Ca anoms  MM, and DTR at both Nelly and Geoff Bay, ensuring zero-centered values means
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------
'''
#!!!!!!!!!!Code check 1!!!!!!!!!!!!!
#making sure all series are centered about mean ~ 0
print(f"GFB Sr/Ca Anom Mean: {np.mean(gfb_srca[valid_gfb]):.2e}")
print(f"GFB MM Anom Mean: {np.mean(gfb_mm[valid_gfb]):.2e}")
print(f"GFB DTR Anom Mean: {np.mean(gfb_dtr[valid_gfb]):.2e}")
print(f"NEL Sr/Ca Anom Mean: {np.mean(nel_srca[valid_nel]):.2e}")
print(f"NEL MM Anom Mean: {np.mean(nel_mm[valid_nel]):.2e}")
print(f"NEL DTR Anom Mean: {np.mean(nel_dtr[valid_nel]):.2e}")

'''
------------------------------------------------------------------------------------------------
STEP 1: PROXY SYSTEM MODEL CALIBRATION AND SUB-MONTHLY ALIASING CHECK
------------------------------------------------------------------------------------------------
'''
'''
1a. CREATING OLS MODEL
'''
#----------Geoffrey Bay-----------#
'''
calibrations strictly over valid gfb (no NaNs)
using np.linalg.lstsq
Model 1: calibrates Sr/Ca' (about 0) to monthly SST about 0 and constant Beta
Model 2: calibrates Sr/Ca about 0 to monthly SST about 0 and Beta and DTR' about 0
'''
y_gfb = gfb_srca[valid_gfb]

#--MODEL 1: SST only (Sr/Ca' = gamma * MM') no DTR correction included
X_gfb_mm = np.column_stack([gfb_mm[valid_gfb]])
c_gfb_mm = np.linalg.lstsq(X_gfb_mm, y_gfb, rcond=None)[0] #have to put this [0] at the end to extract just the coefficient vector directly without tuple unpacing
pred_gfb_mm_val = X_gfb_mm @ c_gfb_mm
r2_gfb_mm = 1.0 - np.sum((y_gfb - pred_gfb_mm_val) **2)/np.sum((y_gfb-np.mean(y_gfb))**2)
rmse_gfb_mm = np.sqrt(np.mean((y_gfb - pred_gfb_mm_val) ** 2))

#--MODEL 2: Full SST + DTR (Sr/Ca' = gamma * MM' + beta *DTR')
X_gfb_full = np.column_stack([gfb_mm[valid_gfb], gfb_dtr[valid_gfb]])
c_gfb_full = np.linalg.lstsq(X_gfb_full, y_gfb, rcond=None)[0]
pred_gfb_full_val = X_gfb_full @ c_gfb_full
r2_gfb_full = 1.0 - np.sum((y_gfb - pred_gfb_full_val) ** 2) / np.sum((y_gfb - np.mean(y_gfb)) ** 2)
rmse_gfb_full = np.sqrt(np.mean((y_gfb - pred_gfb_full_val) ** 2))

#------------Nelly Bay--------------#
'''
calibrations strictly over valid gfb (no NaNs)
using np.linalg.lstsq
Model 1: calibrates Sr/Ca' (about 0) to monthly SST about 0 and constant Beta
Model 2: calibrates Sr/Ca about 0 to monthly SST about 0 and Beta and DTR' about 0
'''
y_nel = nel_srca[valid_nel]

#--MODEL 1: SST only (Sr/Ca' = gamma * MM') no DTR correction included
X_nel_mm = np.column_stack([nel_mm[valid_nel]])
c_nel_mm = np.linalg.lstsq(X_nel_mm, y_nel, rcond=None)[0]
pred_nel_mm_val = X_nel_mm @ c_nel_mm
r2_nel_mm = 1.0 - np.sum((y_nel - pred_nel_mm_val) ** 2) / np.sum((y_nel - np.mean(y_nel)) ** 2)
rmse_nel_mm = np.sqrt(np.mean((y_nel - pred_nel_mm_val) ** 2))

#--MODEL 2: Full SST + DTR (Sr/Ca' = gamma * MM' + beta *DTR')
X_nel_full = np.column_stack([nel_mm[valid_nel], nel_dtr[valid_nel]])
c_nel_full = np.linalg.lstsq(X_nel_full, y_nel, rcond=None)[0]
pred_nel_full_val = X_nel_full @ c_nel_full
r2_nel_full = 1.0 - np.sum((y_nel - pred_nel_full_val) ** 2) / np.sum((y_nel - np.mean(y_nel)) ** 2)
rmse_nel_full = np.sqrt(np.mean((y_nel - pred_nel_full_val) ** 2))

#Printing Calib Summary
print("\n----Step 1 for PSM: Regression Calobration Results----")
print(f"GFB (SST-monthly only): gamma = {c_gfb_mm[0]:.4f} || R^2 = {r2_gfb_mm:.4f}")
print(f"GFB (SST-monthly + DTR): gamma = {c_gfb_full[0]:.4f} || beta = {c_gfb_full[1]:.4f} || R^2 = {r2_gfb_full:.4f} || RMSE = {rmse_gfb_full:.4f}")
print(f"NEL (SST-monthly only): gamma = {c_nel_mm[0]:.4f} || R^2 = {r2_nel_mm:.4f}")
print(f"NEL (SST-monthly + DTR): gamma = {c_nel_full[0]:.4f} || beta = {c_nel_full[1]:.4f} || R^2 = {r2_nel_full:.4f} || RMSE = {rmse_nel_full:.4f}")

#full monthly predictions masked to valid observations -- making sure nans dont mess up our results here
gfb_pred_mm = np.where(valid_gfb, c_gfb_mm[0] * gfb_mm, np.nan)
gfb_pred_full = np.where(valid_gfb, c_gfb_full[0] * gfb_mm + c_gfb_full[1] * gfb_dtr, np.nan)

nel_pred_mm = np.where(valid_nel, c_nel_mm[0] * nel_mm, np.nan)
nel_pred_full = np.where(valid_nel, c_nel_full[0] * nel_mm + c_nel_full[1] * nel_dtr, np.nan)

#3-mo seasonal extremes for modeled Sr/Ca' and Enforced Joint Elgibility (reasonable non-NaN data in both gfb and nel)
gfb_pred_mm_sum, _, gfb_pred_mm_win, _ = get_annual_malleable_extremes(gfb_pred_mm, years, months, t_dec, invert=True)
nel_pred_mm_sum, _, nel_pred_mm_win, _ = get_annual_malleable_extremes(nel_pred_mm, years, months, t_dec, invert=True)
gfb_pred_mm_sum, nel_pred_mm_sum = enforce_joint_season_eligibility(gfb_pred_mm_sum, nel_pred_mm_sum)
gfb_pred_mm_win, nel_pred_mm_win = enforce_joint_season_eligibility(gfb_pred_mm_win, nel_pred_mm_win)

gfb_pred_full_sum, _, gfb_pred_full_win, _ = get_annual_malleable_extremes(gfb_pred_full, years, months, t_dec, invert=True)
nel_pred_full_sum, _, nel_pred_full_win, _ = get_annual_malleable_extremes(nel_pred_full, years, months, t_dec, invert=True)
gfb_pred_full_sum, nel_pred_full_sum = enforce_joint_season_eligibility(gfb_pred_full_sum, nel_pred_full_sum)
gfb_pred_full_win, nel_pred_full_win = enforce_joint_season_eligibility(gfb_pred_full_win, nel_pred_full_win)

# -- Figure: 2D RMSE Error surface and Calibrated Timeseries (inverted Y for Sr/Ca')
#gamma grid: sst sensitivity (-0.070 to -0.0150 mmol mol deg C)
#beta grid: diurnal temp rang sensitivity (-0.20 to +0.70 mmol mol degC)
gamma_grid = np.linspace(-0.070, -0.0150, 120)
beta_grid = np.linspace(-0.020, 0.070, 120)
#create 2D coordinate matrices (120 x120) so every gamma beta pair is evaluated
GG, BB = np.meshgrid(gamma_grid, beta_grid)

#eval RMSE (gamma, beta) over GFB observations
y_g = gfb_srca[valid_gfb] #obs Sr/Ca' anoms
mm_g = gfb_mm[valid_gfb] #obs monthly mean SST anoms
dtr_g = gfb_dtr[valid_gfb] #obs dtr anoms
rmse_surface = np.zeros_like(GG) #preallocate 2d array to store rmse at each gridpoint
#loop over all paramater comos and calculate model RMSE
for i_b in range(BB.shape[0]):
    for j_g in range(GG.shape[1]):
        #forward lin model prediction
        pred_ij = GG[i_b, j_g] * mm_g + BB[i_b, j_g] * dtr_g
        #rmse between obs Sr/Ca' and candidate model pred
        rmse_surface[i_b, j_g] = np.sqrt(np.mean((y_g - pred_ij)**2))
#initialize figure with 2x2 gridspec layout
#left column spans both rows 
#right column splits into top and bottom timeseries panels
fig1 = plt.figure(figsize=(13,7.5), constrained_layout=True)
gs1 = fig1.add_gridspec(2, 2, width_ratios=[1.05, 1.45])
# Panel 1(a): 2D RMSE Error Surface
ax1a = fig1.add_subplot(gs1[:, 0])
cf = ax1a.contourf(GG, BB, rmse_surface, levels=25, cmap="viridis_r")
cs = ax1a.contour(GG, BB, rmse_surface, levels=12, colors="white", linewidths=0.6, alpha=0.7)
ax1a.clabel(cs, inline=True, fontsize=7.5, fmt="%.3f")
ax1a.plot(c_gfb_full[0], c_gfb_full[1], "r*", markersize=14, markeredgecolor="white",
          label=f"OLS Analytical ($\\gamma={c_gfb_full[0]:.4f}, \\beta={c_gfb_full[1]:.4f}$)")
ax1a.axhline(0, color="white", linestyle="--", lw=1.0, alpha=0.8, label="$\\beta_{\\mathrm{GFB}} = 0$ (No DTR)")
ax1a.set_xlabel("$\\gamma_{\\mathrm{GFB}}$ (mmol mol$^{-1}$ °C$^{-1}$)")
ax1a.set_ylabel("$\\beta_{\\mathrm{GFB}}$ (mmol mol$^{-1}$ °C$^{-1}$)")
ax1a.set_title("1(a) GFB 2D Calibration RMSE Surface")
ax1a.legend(loc="upper right", fontsize=8, frameon=True)
cbar1 = fig1.colorbar(cf, ax=ax1a, pad=0.02)
cbar1.set_label("RMSE (mmol mol$^{-1}$)")

# Panel 1(b)-top: Geoffrey Bay Timeseries (Inverted Sr/Ca' y-axis)
ax1b_top = fig1.add_subplot(gs1[0, 1])
ax1b_top.plot(t_dec, gfb_srca, "k-", lw=1.3, label="Observed GFB34A $\\mathrm{Sr/Ca}'$")
ax1b_top.plot(t_dec, gfb_pred_full, color="crimson", lw=1.3,
              label=f"Full PSM ($\\gamma\\mathrm{{MM}}'+\\beta\\mathrm{{DTR}}'$, $R^2={r2_gfb_full:.2f}$)")
ax1b_top.plot(t_dec, gfb_pred_mm, color="royalblue", linestyle="--", lw=1.1,
              label=f"SST-Only ($\\beta=0$, $R^2={r2_gfb_mm:.2f}$)")
ax1b_top.invert_yaxis()  # Paleoclimate convention: warmer = lower Sr/Ca' (upward)
ax1b_top.set_ylabel("GFB $\\mathrm{Sr/Ca}'$ (mmol mol$^{-1}$)")
ax1b_top.set_title("1(b) Observed vs. Forward PSM Timeseries (Warm = Up)")
ax1b_top.legend(loc="lower left", fontsize=7.8, ncol=2, frameon=True)
ax1b_top.grid(True, alpha=0.3)

# Panel 1(b)-bottom: Nelly Bay Timeseries (Inverted Sr/Ca' y-axis)
ax1b_bot = fig1.add_subplot(gs1[1, 1], sharex=ax1b_top)
ax1b_bot.plot(t_dec, nel_srca, "k-", lw=1.3, label="Observed NEL29A_C $\\mathrm{Sr/Ca}'$")
ax1b_bot.plot(t_dec, nel_pred_full, color="darkorange", lw=1.3,
              label=f"Full PSM ($R^2={r2_nel_full:.2f}$)")
ax1b_bot.plot(t_dec, nel_pred_mm, color="teal", linestyle="--", lw=1.1,
              label=f"SST-Only ($\\beta=0$, $R^2={r2_nel_mm:.2f}$)")
ax1b_bot.invert_yaxis()
ax1b_bot.set_xlabel("Decimal Year")
ax1b_bot.set_ylabel("NEL $\\mathrm{Sr/Ca}'$ (mmol mol$^{-1}$)")
ax1b_bot.legend(loc="lower left", fontsize=7.8, ncol=2, frameon=True)
ax1b_bot.grid(True, alpha=0.3)

plt.savefig("clasp410_fig1_calibration.png", dpi=200)
plt.show()
'''
----------------------------------------------------------------------------------------------------------------------------
STEP 2: CREATING STOCHASTIC ENSEMBLE N = 10,000 WHITE AND RED NOISE: DO THEY EXPLAIN REVERSAL SUMMERS? NEL > GFB Sr/Ca'
----------------------------------------------------------------------------------------------------------------------------
'''
'''
DEFINITIONS
White Noise: Epsilon_t, a sequence of independent, identically distributed random draws with zero mean and constant variance (main eq. on lab guide). 
    Has no memory, knowing that the error in month t was positive tells yoy nothing about month t+1
Red Noise AR(1): Autocorrelated noise generated by first-order autoregressive process, where each months noise retains a fraction of the previous month's anom plus a fresh white noise shock
    persistent memory across consecutive months (phi1 ~ 0.55-0.58) creating multi-month +/- excursion that can shift a 3-mo rolling seasonal peak, concentrating
    variance at longer timescales to mimic unmodeled reef-flat microclimate & coral calcification smoothing
    vital effect noise + unmeasured enviro noise + age-model and sample smoothing + analytical measurement noise
both must be simulated on continous monthly grid dt=1 before applying NaN masks    
'''

'''
2a. Creating Noise Simulation Parameters
'''
#our residuals is our noise
#1D residual arrays
res_gfb = gfb_srca - gfb_pred_full #whatever is actual - predicted is our residual and unexplained. is it explained by noise? if not, p < 0.05. 
res_nel = nel_srca - nel_pred_full

#total residual st dev (used directly for white noise variance)
std_res_gfb = np.nanstd(res_gfb, ddof=1)
std_res_nel = np.nanstd(res_nel, ddof=1)

#lag-1 autocorrelation (phi1) across consecutivie finite month pairs (red noise)
pair_gfb = np.isfinite(res_gfb[:-1]) & np.isfinite(res_gfb[1:])
phi_gfb  = np.corrcoef(res_gfb[:-1][pair_gfb], res_gfb[1:][pair_gfb])[0, 1]
pair_nel = np.isfinite(res_nel[:-1]) & np.isfinite(res_nel[1:])
phi_nel  = np.corrcoef(res_nel[:-1][pair_nel], res_nel[1:][pair_nel])[0, 1]

#scaling down monthly white noise shocks so AR(1) memory accumulates over time, resulting in exact same variance as observed regression residuals
# Innovation standard deviation for AR(1) so stationary variance equals std_res^2
sig_eps_gfb = std_res_gfb * np.sqrt(1.0 - phi_gfb ** 2)
sig_eps_nel = std_res_nel * np.sqrt(1.0 - phi_nel ** 2)

print(f"Noise Params-> \nGEOFFREY BAY: std_res = {std_res_gfb:.4f}, phi1 = {phi_gfb:.3f}, sigma_eps = {sig_eps_gfb:.4f}")
print(f"NELLY BAY: std_res = {std_res_nel:.4f}, phi1 = {phi_nel:.3f}, sigma_eps = {sig_eps_nel:.4f}")

'''
2b. N = 10,000 STOCHASTIC ENSEMBLES ---> WHITE VS. RED AR(1) NOISE CONTRIBUTIONS TO SR/CA EXPRESSION IN SUMMER PEAK REVERSALS
'''
#Counting the number of peak reversals (nel > gfb in 3-mo summer mean anom Sr/Ca) there are in record
obs_diff_sum = gfb_srca_sum - nel_srca_sum #reversals in srca
pred_mm_diff_sum = gfb_pred_mm_sum - nel_pred_mm_sum #reversals in mm
pred_full_diff_sum = gfb_pred_full_sum - nel_pred_full_sum #reversals in full sum

valid_seasons = np.isfinite(obs_diff_sum)
n_season = int(np.sum(valid_seasons))

obs_reversals = int(np.sum(obs_diff_sum[valid_seasons] > 0)) #count
pred_mm_reversals = int(np.sum(pred_mm_diff_sum[valid_seasons] > 0)) #count
pred_full_reversals = int(np.sum(pred_full_diff_sum[valid_seasons] > 0)) #count

#Simulating N = 10,000 continous realizations (randomly) over M = 204 months 1996-2012 with MM, DTR, and Sr/Ca all non-NaN
rng = np.random.default_rng(67) #random number generator
M = len(t_dec) #here we pass our time interval in months M = 204
N = 10000 #number of iterations

#Type 1: White Noise (phi1 = 0, memory-less monthly shocks with variance = std_res^2)
white_gfb = rng.normal(0.0, std_res_gfb, size=(M, N)) #applying normal distribution of random variance randomly generated over time w no memory
white_nel = rng.normal(0.0, std_res_nel, size=(M,N))

#Type 2: Red Noise / AR(1) (noise[t] = phi1 * noise[t-1] + eps[t])
red_gfb = np.zeros((M, N)) #first make empty shape of array
red_nel = np.zeros((M, N))

red_gfb[0, :] = rng.normal(0.0, std_res_gfb, size=N)
red_nel[0, :] = rng.normal(0.0, std_res_nel, size=N)

eps_gfb = rng.normal(0.0, sig_eps_gfb, size=((M, N)))
eps_nel = rng.normal(0.0, sig_eps_nel, size=((M, N)))

#apply loop through time since red noise has memory and will infleunce +1 month
for t in range(1, M):
    red_gfb[t, :] = phi_gfb*red_gfb[t-1,:] + eps_gfb[t, :]
    red_nel[t, :] = phi_nel * red_nel[t-1,:] + eps_nel[t, :]

#add deterministic SST+DTR signal + noise, THEN project observed NaN masks
'''
Projecting NaN mask AFTER SST+DTR signal + noise is CRITICAL Because...
1. Preserving continous AR(1) memory through finite continous months and no gaps in data
2. not creating artificial simulated reversal coutns (ksim) where NaNs in either GFB34A or NEL29A_C, or 
gaps in temp loggers restrict 3-mo summer windows are valid and testable.If the synthetic ensemble kept the valid
simulated values inside months where the real dataset had NaNs, the simulation would have more opportunities to create reversals
than the real actual data, biasing ksim and P(ksim => kobs) upward.
'''
#---White noise scenario---
Y_white_gfb = gfb_pred_full[:, None] + white_gfb
Y_white_nel = nel_pred_full[:, None] + white_nel
Y_white_gfb[~valid_gfb, :] = np.nan
Y_white_nel[~valid_nel, :] = np.nan
#---Red noise AR(1) scenario---
Y_red_gfb = gfb_pred_full[:, None] + red_gfb
Y_red_nel = nel_pred_full[:, None] + red_nel
Y_red_gfb[~valid_gfb, :] = np.nan
Y_red_nel[~valid_nel, :] = np.nan

#!!!!!!!Code Check #2:!!!!!!!!
chk_gfb = valid_gfb & np.isfinite(gfb_pred_full)
chk_nel = valid_nel & np.isfinite(nel_pred_full)

tol_gfb = 2 * std_res_gfb/np.sqrt(N)
tol_nel = 2 * std_res_nel/np.sqrt(N)
#loop thru stochastic noise models
print("\n--- Code Check #2: Ensemble N = 10,000 Mean and Std. Dev. Convergence ---")
for label, Y_g, Y_n in [("Model A (White Noise)", Y_white_gfb, Y_white_nel),
                        ("Model B (Red AR(1))  ", Y_red_gfb, Y_red_nel)]:
    err_g = np.abs(np.mean(Y_g[chk_gfb, :], axis=1) - gfb_pred_full[chk_gfb])
    err_n = np.abs(np.mean(Y_n[chk_nel, :], axis=1) - nel_pred_full[chk_nel])
    #calculate % of valid months whose enemble mean falls with +/- 2 std. errors
    pct_in_g = 100.0 * np.mean(err_g <= tol_gfb)
    pct_in_n = 100.0 * np.mean(err_n <= tol_nel)
    #calculating avg empirical std dev across all N realizations ddof=1
    #verifies stationary noise variance matches the target OLS residual std dev (sigma_i)
    emp_std_g = np.mean(np.std(Y_g[chk_gfb, :], axis=1, ddof=1))
    emp_std_n = np.mean(np.std(Y_n[chk_nel, :], axis=1, ddof=1))

    print(f"{label} -> GFB: {pct_in_g:.1f}% months within ±2*SE ({tol_gfb:.5f}), "
          f"mean_err={np.mean(err_g):.5f}, mean_std={emp_std_g:.4f} (target={std_res_gfb:.4f})")
    print(f"{label} -> NEL: {pct_in_n:.1f}% months within ±2*SE ({tol_nel:.5f}), "
          f"mean_err={np.mean(err_n):.5f}, mean_std={emp_std_n:.4f} (target={std_res_nel:.4f})")

'''
Part 2c: Build vectorized 3 mo hypothesis test (overall and year specific p vals)
'''
# Build centered 3-month rolling average across (M, N) ensemble matrices (min_periods = 2)
def rolling_3mo_2d(arr_2d):
    """Centered 3-month rolling mean along axis=0 requiring >= 2 finite values."""
    #matrix dimensions 204 M monthly timesteps, N 10,000 ensembles
    M_len, N_cols = arr_2d.shape
    #matrix filled with NaNs so ineligible edge/gap months stay masked
    out = np.full((M_len, N_cols), np.nan)
    #slide 3-month centered window and take avg
    for t in range(M_len):
        win = arr_2d[max(0, t - 1) : min(M_len, t + 2), :]
        #count how many valid months exist inside the 3-mo window
        cnt = np.sum(np.isfinite(win), axis=0)
        #suppress Nans and calculate mean for 3 mo window
        with np.errstate(invalid="ignore"):
            mean_w = np.nanmean(win, axis=0)
        out[t, :] = np.where(cnt >= 2, mean_w, np.nan) #require two valid months for a three mo rolling mean
    return out

def ensemble_summer_reversals(Y_g_2d, Y_n_2d, years_arr, months_arr):
    """
    Vectorized adaptable 3-month Austral summer peak detector (Oct y to May y+1)
    across all N columns simultaneously. Returns (k_sim_per_run, rev_matrix_season_by_N, season_list).
    """
    #3 mo rolling means for gfb and nel
    r3_g = rolling_3mo_2d(Y_g_2d)
    r3_n = rolling_3mo_2d(Y_n_2d)
    #define the 16 austral summer seasons 
    seasons = list(range(1996, 2012))  # 16 Austral summers: 1996/97 through 2011/12
    rev_mat = np.zeros((len(seasons), Y_g_2d.shape[1]), dtype=bool)
    valid_season_mask = np.zeros(len(seasons), dtype=bool)
    #look in each summer window (oct-dec of each yr y through jan-may of year y+1)
    for s_i, y in enumerate(seasons):
        smask = ((years_arr == y) & (months_arr >= 10)) | ((years_arr == y + 1) & (months_arr <= 5))
        sub_g = r3_g[smask, :]
        sub_n = r3_n[smask, :]
        # Check if observed/ensemble window has valid 3-month peaks in BOTH bays (joint eligibility)
        has_g = np.any(np.isfinite(sub_g), axis=0)
        has_n = np.any(np.isfinite(sub_n), axis=0)
        both_ok = has_g & has_n
        #if so cary forward
        if np.any(both_ok):
            valid_season_mask[s_i] = True
            #locate the warmest 3 mo window summer peak
            with np.errstate(all="ignore"):
                min_g = np.nanmin(sub_g, axis=0)  # Warmest 3-mo summer peak (lowest Sr/Ca')
                min_n = np.nanmin(sub_n, axis=0)
            # Reversal occurs when NEL summer peak <= GFB summer peak (min_n < min_g)
            rev_mat[s_i, :] = both_ok & (min_n < min_g)
    #sum reversal across all 16 years of summer seasons to get total reversals count k_sim for each realization
    k_per_run = np.sum(rev_mat, axis=0)
    return k_per_run, rev_mat, seasons

# Evaluate observed 1D record using the exact same vectorized detector to find k_obs and reversal yrs
k_obs_vec, obs_rev_mat, season_list = ensemble_summer_reversals(
    gfb_srca[:, None], nel_srca[:, None], years, months
)
k_obs_p2 = int(k_obs_vec[0])
obs_rev_labels = [f"{y}/{str(y+1)[2:]}" for y, flag in zip(season_list, obs_rev_mat[:, 0]) if flag]

# Evaluate Model A (White Noise) and Model B (AR(1) Red Noise) across N = 10,000 runs
k_white, rev_white_mat, _ = ensemble_summer_reversals(Y_white_gfb, Y_white_nel, years, months)
k_red, rev_red_mat, _ = ensemble_summer_reversals(Y_red_gfb,   Y_red_nel,   years, months)

#calculating statistical p values P(k_sum >= k_obs)
p_white_overall = np.mean(k_white >= k_obs_p2)
p_red_overall = np.mean(k_red   >= k_obs_p2)

print(f"\n--- PART 2: STOCHASTIC ENSEMBLE HYPOTHESIS TEST (N = {N})---")
print(f"Observed Reversals (Oct y - May y+1): k_obs = {k_obs_p2} -> {obs_rev_labels}")
print(f"Model A (White Noise): Mean k = {np.mean(k_white):.2f} | P(k >= {k_obs_p2}) = {p_white_overall:.4f}")
print(f"Model B (AR(1) Red): Mean k = {np.mean(k_red):.2f} | P(k >= {k_obs_p2}) = {p_red_overall:.4f}")
print("\nYear-Specific Reversal Probabilities (for observed reversal summers):")
for s_i, y in enumerate(season_list):
    if obs_rev_mat[s_i, 0]:
        print(f"  Summer {y}/{str(y+1)[2:]}: P_white = {np.mean(rev_white_mat[s_i, :]):.4f} | "
              f"P_red_AR1 = {np.mean(rev_red_mat[s_i, :]):.4f}")

        
#--Figure: Residual Diagnostics and Stochastic Ensemble Evnelopes
fig2 = plt.figure(figsize=(13, 8.2), constrained_layout=True)
gs2 = fig2.add_gridspec(3, 2, height_ratios=[1.0, 1.15, 1.15])

#Panels 2(a) & 2(b): Residual Histograms + Gaussian PDF + Lag-1 Autocorrelation
for idx_b, (ax_h, res_arr, std_r, phi_r, title_b) in enumerate([
    (fig2.add_subplot(gs2[0, 0]), res_gfb[valid_gfb], std_res_gfb, phi_gfb, "2(a) GFB34A Residuals"),
    (fig2.add_subplot(gs2[0, 1]), res_nel[valid_nel], std_res_nel, phi_nel, "2(b) NEL29A_C Residuals"),
]):
    ax_h.hist(res_arr, bins=18, density=True, color="steelblue", edgecolor="white", alpha=0.75, label="OLS Residuals")
    x_pdf = np.linspace(-4 * std_r, 4 * std_r, 200)
    y_pdf = (1.0 / (std_r * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (x_pdf / std_r) ** 2)
    ax_h.plot(x_pdf, y_pdf, "r-", lw=2, label=f"$\\mathcal{{N}}(0, \\sigma^2)$, $\\sigma={std_r:.4f}$")
    ax_h.set_xlabel("Residual $\\mathrm{Sr/Ca}'$ (mmol mol$^{-1}$)")
    ax_h.set_ylabel("Density")
    ax_h.set_title(f"{title_b} ($\\rho_1 = {phi_r:.3f}$)")
    ax_h.legend(loc="upper right", fontsize=8, frameon=True)
    ax_h.grid(True, alpha=0.3)

#Panel 2(c) top: GFB 50% & 95% Prediction Intervals (White vs AR(1) Red)
ax2c_gfb = fig2.add_subplot(gs2[1, :])
q_red_g = np.nanpercentile(Y_red_gfb, [2.5, 25, 75, 97.5], axis=1)
q_wht_g = np.nanpercentile(Y_white_gfb, [2.5, 97.5], axis=1)
ax2c_gfb.fill_between(t_dec, q_red_g[0], q_red_g[3], color="salmon", alpha=0.30, label="AR(1) Red 95% PI")
ax2c_gfb.fill_between(t_dec, q_red_g[1], q_red_g[2], color="salmon", alpha=0.55, label="AR(1) Red 50% PI")
ax2c_gfb.plot(t_dec, q_wht_g[0], "b:", lw=0.9, alpha=0.7, label="White Noise 95% Bounds")
ax2c_gfb.plot(t_dec, q_wht_g[1], "b:", lw=0.9, alpha=0.7)
ax2c_gfb.plot(t_dec, gfb_srca, "k-", lw=1.4, label="Observed GFB34A $\\mathrm{Sr/Ca}'$")
for y in season_list:
    if obs_rev_mat[season_list.index(y), 0]:
        ax2c_gfb.axvspan(y + 0.75, y + 1.35, color="gold", alpha=0.25)
ax2c_gfb.invert_yaxis()
ax2c_gfb.set_ylabel("GFB $\\mathrm{Sr/Ca}'$ (mmol mol$^{-1}$)")
ax2c_gfb.set_title("2(c) Stochastic Ensemble Envelopes (Gold = Observed Reversal Summers, Warm = Up)")
ax2c_gfb.legend(loc="lower left", fontsize=7.8, ncol=4, frameon=True)
ax2c_gfb.grid(True, alpha=0.3)

# Panel 2(c) bottom: NEL 50% & 95% Prediction Intervals
ax2c_nel = fig2.add_subplot(gs2[2, :], sharex=ax2c_gfb)
q_red_n = np.nanpercentile(Y_red_nel, [2.5, 25, 75, 97.5], axis=1)
q_wht_n = np.nanpercentile(Y_white_nel, [2.5, 97.5], axis=1)
ax2c_nel.fill_between(t_dec, q_red_n[0], q_red_n[3], color="skyblue", alpha=0.35, label="AR(1) Red 95% PI")
ax2c_nel.fill_between(t_dec, q_red_n[1], q_red_n[2], color="skyblue", alpha=0.60, label="AR(1) Red 50% PI")
ax2c_nel.plot(t_dec, q_wht_n[0], "navy", linestyle=":", lw=0.9, alpha=0.7, label="White Noise 95% Bounds")
ax2c_nel.plot(t_dec, q_wht_n[1], "navy", linestyle=":", lw=0.9, alpha=0.7)
ax2c_nel.plot(t_dec, nel_srca, "k-", lw=1.4, label="Observed NEL29A_C $\\mathrm{Sr/Ca}'$")
for y in season_list:
    if obs_rev_mat[season_list.index(y), 0]:
        ax2c_nel.axvspan(y + 0.75, y + 1.35, color="gold", alpha=0.25)
ax2c_nel.invert_yaxis()
ax2c_nel.set_xlabel("Decimal Year")
ax2c_nel.set_ylabel("NEL $\\mathrm{Sr/Ca}'$ (mmol mol$^{-1}$)")
ax2c_nel.legend(loc="lower left", fontsize=7.8, ncol=4, frameon=True)
ax2c_nel.grid(True, alpha=0.3)

plt.savefig("clasp410_fig2_residuals_ensemble.png", dpi=200)
plt.show()

'''
Part 2d: Noise multiplier sweep
'''
#defining noise scaling grid 
alpha_grid = np.round(np.arange(0.5, 3.01, 0.1), 1)
n_sweep_ens = 2000  #Fast, converged 'Monte Carlo' ensemble per alpha step
p_alpha_red, r2_alpha_gfb, rmse_alpha_gfb = [], [], [] #storing for later

#precompute total sum of squares for observed GFB34A Sr/Ca'
y_obs_g_valid = gfb_srca[valid_gfb]
ss_tot_g = np.sum((y_obs_g_valid - np.mean(y_obs_g_valid)) ** 2)

#sweep across noise multipliers to test the noise skill trade off:
#does inflating proxy noise enough to explain k_obs = 4 destroy full-record R^2?
for alpha in alpha_grid:
    #add scaled AR(1) red noise to deterministic linear predictions, then apply NaN masks
    Y_g_a = gfb_pred_full[:, None] + alpha * red_gfb[:, :n_sweep_ens]
    Y_n_a = nel_pred_full[:, None] + alpha * red_nel[:, :n_sweep_ens]
    Y_g_a[~valid_gfb, :] = np.nan
    Y_n_a[~valid_nel, :] = np.nan
    #count 3 mo summer reversals across all 2,000 runs for GFB, NEL, and their years/months
    k_a, _, _ = ensemble_summer_reversals(Y_g_a, Y_n_a, years, months)
    p_alpha_red.append(np.mean(k_a >= k_obs_p2))
    # Compute mean R^2 and RMSE across synthetic ensemble members vs observed GFB34A
    diffs = Y_g_a[valid_gfb, :] - y_obs_g_valid[:, None]
    r2_members = 1.0 - np.sum(diffs ** 2, axis=0) / ss_tot_g
    rmse_members = np.sqrt(np.mean(diffs ** 2, axis=0))
    r2_alpha_gfb.append(np.mean(r2_members))
    rmse_alpha_gfb.append(np.mean(rmse_members))

#create figure 3, 1 row 2 columns, for hypothesis testing and sensitivity diagnostics
fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12.5, 5.0), constrained_layout=True)

#Panel 3(a): Empirical Null Distribution of k_sim (White vs AR(1) Red)
bins_k = np.arange(-0.5, max(np.max(k_red), k_obs_p2) + 1.5, 1.0)
ax3a.hist(k_white, bins=bins_k, density=True, alpha=0.55, color="steelblue", edgecolor="white",
          label=f"White Noise ($p={p_white_overall:.3f}$)")
ax3a.hist(k_red, bins=bins_k, density=True, alpha=0.55, color="crimson", edgecolor="white",
          label=f"AR(1) Red Noise ($p={p_red_overall:.3f}$)")
ax3a.axvline(k_obs_p2, color="black", linestyle="--", lw=2.0, label=f"Observed $k_{{obs}} = {k_obs_p2}$")
ax3a.set_xlabel("Number of 3-Month Summer Reversals ($k_{sim}$)")
ax3a.set_ylabel("Probability Density")
ax3a.set_title(f"3(a) Null Distribution of Reversals ($N = {N}$)")
ax3a.legend(loc="upper right", fontsize=8.5, frameon=True)
ax3a.grid(True, alpha=0.3)

#Panel 3(b): Noise-Skill Trade-Off Sweep (alpha_noise in [0.5, 3.0])
ax3b_r = ax3b.twinx()
l_p = ax3b.plot(alpha_grid, p_alpha_red, "-o", color="crimson", lw=2, ms=4,
                label=f"AR(1) $P(k_{{sim}} \\geq {k_obs_p2})$")
l_r2 = ax3b_r.plot(alpha_grid, r2_alpha_gfb, "-s", color="teal", lw=2, ms=4,
                   label="GFB Ensemble Mean $R^2$")
ax3b.axhline(0.05, color="black", linestyle=":", lw=1.1, label="$p = 0.05$ Threshold")
ax3b.axvline(1.0, color="gray", linestyle="--", lw=1.1, label="Observed Noise ($\\alpha = 1.0$)")
ax3b.set_xlabel("Noise Multiplier $\\alpha_{\\mathrm{noise}}$")
ax3b.set_ylabel(f"Reversal Probability $P(k_{{sim}} \\geq {k_obs_p2})$", color="crimson")
ax3b_r.set_ylabel("GFB Full-Record Ensemble $R^2$", color="teal")
ax3b.set_title("3(b) Noise–Skill Trade-Off Sweep ($\\alpha_{\\mathrm{noise}} \\in [0.5, 3.0]$)")

lines3 = l_p + l_r2
ax3b.legend(lines3, [ln.get_label() for ln in lines3], loc="center right", fontsize=8.5, frameon=True)
ax3b.grid(True, alpha=0.3)

plt.savefig("clasp410_fig3_hypothesis_sweep.png", dpi=200)
plt.show()

'''
adding growth parameters as a function to the Sr/Ca model-- Does growth truncation explain reversal summers better?
PART 3: COUPLED PHASE-SPACE PORTRAIT & NONLINEAR THERMAL TRUNCATION SWEEP
'''
#using real annual growth data also available on github, lets see how growth contraints can impact Sr/Ca'
growth_csv = os.path.join(folder_path, "magnetic_corals_growth_params.csv")

#loading csv, sorting and reading rows and oragnizing into arrays
if os.path.exists(growth_csv):
    g_yr, gfb_ext, gfb_calc, gfb_den, nel_ext, nel_calc, nel_den = [], [], [], [], [], [], []
    with open(growth_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        for row in reader:
            g_yr.append(int(float(row["year"])))
            gfb_ext.append(float(row["gfb_ext"]))
            gfb_calc.append(float(row["gfb_calc"]))
            gfb_den.append(float(row["gfb_den"]))
            nel_ext.append(float(row["nel_ext"]))
            nel_calc.append(float(row["nel_calc"]))
            nel_den.append(float(row["nel_den"]))
    g_yr = np.array(g_yr)
    gfb_ext, gfb_calc, gfb_den = np.array(gfb_ext), np.array(gfb_calc), np.array(gfb_den)
    nel_ext, nel_calc, nel_den = np.array(nel_ext), np.array(nel_calc), np.array(nel_den)

#identify normal and reversal yrs, control test 
    rev_growth_yrs = np.isin(g_yr, [1998, 1999, 2009])
    norm_growth_yrs = ~rev_growth_yrs & np.isfinite(gfb_ext) & np.isfinite(nel_ext)
    print("\n---Part 3a: Sclerochronology (1996–2011)---")
    print(f"Reversal Summers (1998, 1999, 2009) | GFB Ext = {np.nanmean(gfb_ext[rev_growth_yrs]):.3f} cm/yr "
          f"vs Normal = {np.nanmean(gfb_ext[norm_growth_yrs]):.3f} cm/yr "
          f"({100*(np.nanmean(gfb_ext[rev_growth_yrs])/np.nanmean(gfb_ext[norm_growth_yrs])-1):+.1f}%)")
    print(f"Reversal Summers (1998, 1999, 2009) | NEL Ext = {np.nanmean(nel_ext[rev_growth_yrs]):.3f} cm/yr "
          f"vs Normal = {np.nanmean(nel_ext[norm_growth_yrs]):.3f} cm/yr "
          f"({100*(np.nanmean(nel_ext[rev_growth_yrs])/np.nanmean(nel_ext[norm_growth_yrs])-1):+.1f}%)")

'''
Recheck 1-2 of lab, important for this component that this is all secure before moving forward
'''
#unpack previouslt calibrated part 1 and part 2 OLS paramsfor GFB
#to serve as the unattenuated linear baseline prior to applying thermal stress truncation
#   - gamma_gfb, beta_gfb : fitted linear sensitivities to monthly mean SST (MM') and DTR'
#   - gfb_lin_pred: deterministic linear Sr/Ca' prediction timeseries (NaN-masked)
#   - gfb_resid: monthly OLS residual vector (observed minus linear prediction)
#   - r2_gfb_lin: baseline linear variance explained (R^2 = 0.7696)
#   - sig_gfb: AR(1) white-noise innovation standard deviation (sigma_eta = 0.0579)
gamma_gfb, beta_gfb = c_gfb_full[0], c_gfb_full[1]
gfb_lin_pred, gfb_resid, r2_gfb_lin = gfb_pred_full, res_gfb, r2_gfb_full
sig_gfb = sig_eps_gfb
#unpacking matching linear calibationa nd AR(1) noise params for NEL
#R^2 = 0.6627, sigma_eta = 0.0466
gamma_nel, beta_nel = c_nel_full[0], c_nel_full[1]
nel_lin_pred, nel_resid, r2_nel_lin = nel_pred_full, res_nel, r2_nel_full
sig_nel = sig_eps_nel
#Adaptable 3-Month Summer Peak Reversal Detector (Oct y-1, May y)
coral_years_all = np.arange(int(np.min(years)) + 1, int(np.max(years)) + 1) #total yrs in record 
'''
Part 2c. Adaptable 3 mo summer extrema hypothesis on peak reversals (moving back to part 2C)
'''
def count_3mo_reversals(g_series, n_series, return_windows=False):
    '''
    Detect summer Sr/Ca' reversals across paleorecords
    For each austral growth year y spanning Jul y-1 to Jun y, this function scans all valid 3-mo rolling windows in Oct(y-1)-May(y)
    to locate the warmest mean 3-mo window (min Sr/Ca' anom) and checks whether Nelly Bay records a warmer summer peak than Geoffrey Bay
    (mean(n_series) < mean(g_sseries))

    Inputs:
    g_series: np.array 1D float of monthly Sr/Ca' anoms for Geoffrey Bay
    n_series: np.array 1D float of monthly Sr/Ca' anoms for Nelly Bay
    coral_years_all: np.array 1D int of sorted austral coral growth years evaluated
    years, months: np.array 1D int calendar yr and month matching g_series and n_series
    Outputs:
    k: int total number of summers exhibiting 3 mo peak Sr/Ca' anom reversal (NEL warmer than GFB)
    rev_years: tuple of austral years coral experiences reversal
    '''
    rev_years = []
    rev_indices = []
    for y in coral_years_all:
        #creeating mask looking at the 8-month austral summer window (Oct-Dec of year y-1 and Jan-May of year y)
        smask = ((years == y - 1) & (months >= 10)) | ((years == y) & (months <= 5))
        #convert boolean mask into interger array, where each indices belonging to individual summer
        s_idx = np.where(smask)[0]
        #iniitializing trackers to find the warmest consectuvie 3-mo window (most neg. Sr/Ca')
        best_comb = np.inf #trackes the lowest by combined 3-mo mean Sr/Ca' found so far
        best_w = None #tracks the 3 array indices of that warmest window
        #slide a 3-mo window across summer months
        for w_start in range(len(s_idx) - 2):
            #grab 3 consecutive monthly indices starting at w_start
            w_idx = s_idx[w_start : w_start + 3]
            #require all 3 mos to be non-NaN values
            if np.all(np.isfinite(g_series[w_idx])) and np.all(np.isfinite(n_series[w_idx])):
                #calculate the 3-mo Sr/Ca' mean (lower values for summer), both GFB and NEL bays, where NEL>GFB (or actually, NEl < GFB because Sr/Ca' is inverse)
                comb = np.mean(g_series[w_idx]) + np.mean(n_series[w_idx])
                #if this 3-mo window is warmer (more neg. Sr/Ca') than previous windows, save it
                if comb < best_comb:
                    best_comb = comb
                    best_w = w_idx
        #after checking all candidates for a calendar yr, verify at least one 3-mo window exists in that calendar yr (no NaN data for 8-mos)
        if best_w is not None:
            if np.mean(n_series[best_w]) < np.mean(g_series[best_w]): #checking to see if NEL is warmer than GFB in a given 3-mo seasonal window yr 
                rev_years.append(y) #record the reversal yr
                rev_indices.append(best_w) #record the 3 mo indiced for later
    #return the int. count of reversal summers (k)
    if return_windows:
        return len(rev_years), rev_years, rev_indices
    return len(rev_years)
k_obs, obs_rev_years, obs_rev_windows = count_3mo_reversals(gfb_srca, nel_srca, return_windows=True) #now applying function looking for reversal years in our observed record
print(f"Observed 3-Month Summer Reversals: k_obs = {k_obs} ({obs_rev_years})")

#(Mean seasonal peak ~28.6°C so normal summers remain below T_crit ~ 30.0–31.5°C
#while extreme marine heatwaves cross T_crit and trigger truncation
if np.nanmean(gfb_mm) < 10.0: #if the monthly mean SST anom stores of GFB is < 10,
    clim_sst = 25.5 + 3.1 * np.cos(2.0 * np.pi * (months - 1.5) / 12.0) #build magnetic island baseline seasonal SST
    gfb_tmax = (clim_sst + gfb_mm) + 0.5 * (1.4 + gfb_dtr) #reconstruct abs daily max temp at GFB: Tmax = (Climatology + MM') + 0.5 * (Mean DTR GFB + DTR')
    nel_tmax = (clim_sst + nel_mm) + 0.5 * (0.7 + nel_dtr) #do the same for NEL
else:
    # If gfb_mm and nel_mm are already absolute temperatures in °C, compute T_max = MM + 0.5 * DTR directly
    gfb_tmax = gfb_mm + 0.5 * gfb_dtr
    nel_tmax = nel_mm + 0.5 * nel_dtr
#Nonlinear Logistic Thermal Stress Attenuation Function (dT_s = 0.3°C)
def apply_thermal_attenuation(mm_anom, dtr_anom, tmax, gamma, beta, t_crit, dt_s=0.3):
    '''
    Attenuate warm temp anomalies when daily max temps approach or exceed the coral's physiological calcifying/bleaching threshold Tcrit

    Inputs:
    mm_anom: np.array 1D monthly mean SST anomaly
    dtr_anom: np.array 1D monthly DTR range anoms
    gamma: float, fitted lienar Sr/Ca' sensitivity to monthly mean SST
    beta: float, fitted linear Sr/Ca sensitivity to diurnal temp range
    t_crit: float, physiological thermal threshold where calcification slows 
    dt_s: float, optional, transition sharpness scale in deg C controlling how abruptly w drops from 1 to 0
    Outputs:
    srca_nl: np.array 1D float, deterministic Sr/Ca' prediction with warm peaks attenuated
    w: np.array 1D float, logistic stress weight in (0,1] where ~1 = unstressed and ~0 = fully truncated calcification
    '''
    #compute smooth logistic stress weight w in (0, 1] where ~1 is unstressed and ~0 is peak stress truncation
    w = 1.0 / (1.0 + np.exp(np.clip((tmax - t_crit) / dt_s, -50.0, 50.0)))
    #scale down positive (warm) SST anomalies by stress weight w, leaving cool cool anomalies (mm_anom <=0) unattenuated
    mm_eff  = np.where(mm_anom > 0, w * mm_anom, mm_anom)
    #scale down positive high heating DTR anomalies by stress weight w, leaving low-DTR months unattenuated
    dtr_eff = np.where(dtr_anom > 0, w * dtr_anom, dtr_anom)
    #return attenuated deterministic Sr/Ca' series and the stress weight time series w
    return gamma * mm_eff + beta * dtr_eff, w

#Setting up for 1D Sensitivity Sweep over Tcrit in [29.5°C, 32.5°C] with 0.1°C steps, with AR(1) red noise Ensemble (as previously established to explain reversal summers with no significance)
rng = np.random.default_rng(67) #random number generator
n_ens = 2000 #number of stochastic ensemble realizations per Tcrit value
N_t = len(years) #total number of monthly time steps in the aligned timeseries

#--Couple Ar(1) Red noise ensemble generation:
#find months where BOTH gfb and nelly bay have valid non-NAN model residuals
ok_res = np.isfinite(gfb_resid) & np.isfinite(nel_resid)
#compute the cross bay correlation between residuals (captures shared regional ocean noise)
rho_res = np.corrcoef(gfb_resid[ok_res], nel_resid[ok_res])[0, 1]
#building a 2x2 innovation covariance matrix that preserves each bays variance and cross-bay correlation
cov_eps = np.array([
    [sig_gfb ** 2, rho_res * sig_gfb * sig_nel],
    [rho_res * sig_gfb * sig_nel, sig_nel ** 2]
])
#Cholesky decomposition (cov_eps L @ L.T) to tranform independent N(0,1) draws into correlated noise
L_cov = np.linalg.cholesky(cov_eps)

#pre-allocate 2D arrays (2000 ensemble metrics x N_t months) for each bay's AR(1) noise
ar1_gfb = np.zeros((n_ens, N_t))
ar1_nel = np.zeros((n_ens, N_t))
#draw standard normal white noise for all months and multiply by L_cov.T to correlate bays
z_all = rng.standard_normal((n_ens, N_t, 2)) @ L_cov.T
#initialize t = 0 frome ach AR(1) process's stationary distribution: sigma/sqrt(1-phi^2)
ar1_gfb[:, 0] = z_all[:, 0, 0] / np.sqrt(1.0 - phi_gfb ** 2)
ar1_nel[:, 0] = z_all[:, 0, 1] / np.sqrt(1.0 - phi_nel ** 2)
#monthly time stepping using AR(1) recurrence: eps[t] = phi * eps[t-1] + innovation[t]
for t in range(1, N_t):
    ar1_gfb[:, t] = phi_gfb * ar1_gfb[:, t - 1] + z_all[:, t, 0]
    ar1_nel[:, t] = phi_nel * ar1_nel[:, t - 1] + z_all[:, t, 1]

#--Unattenuated Linear AR(1) Baseline:
#count 3 mo reversals for each of the 2000 attenuated linear + Ar(1) realizations
#note: gfb_lin_pred and nel_lin_pred carry observed NaN mask, masking after Ar(1) memory is generated
k_base_ens = np.array([
    count_3mo_reversals(gfb_lin_pred + ar1_gfb[m], nel_lin_pred + ar1_nel[m])
    for m in range(n_ens)
])
#empirical p value of baseline ensemble members producing at least k_obs (4) reversals
p_base = np.mean(k_base_ens >= k_obs)
print(f"Unattenuated AR(1) Baseline  | Mean k = {np.mean(k_base_ens):.2f} | P(k >= {k_obs}) = {p_base:.4f} | GFB R^2 = {r2_gfb_lin:.3f}")

#--1D sensitivity sweep over thermal threshold
#create grid of physiological thernak thresholds from 29.5 deg C to 32.5 deg C in 0.1 deg C increments
t_crit_grid = np.round(np.arange(29.5, 32.51, 0.1), 1)
#list to store deterministic  reversal count at each step Tcrit, with ensemble mean k, p-value, and GFB r^2 
sweep_k_det, sweep_k_mean, sweep_p_val, sweep_r2_gfb = [], [], [], []

print("\n--- T_crit Sensitivity Sweep (29.5°C to 32.5°C, dT_s = 0.3°C) ---")
for tc in t_crit_grid:
    #compute nonlinearly attenuated deterministic Sr/Ca' predictions for gfb and nel at threshold tcrit
    g_nl, _ = apply_thermal_attenuation(gfb_mm, gfb_dtr, gfb_tmax, gamma_gfb, beta_gfb, tc, dt_s=0.3)
    n_nl, _ = apply_thermal_attenuation(nel_mm, nel_dtr, nel_tmax, gamma_nel, beta_nel, tc, dt_s=0.3)
    #count how many summer reversals occur purely from deterministic temp forcing (WITHOUT NOISE)
    k_det = count_3mo_reversals(g_nl, n_nl)
    #identify valid gfb months to compute full record variance explained (R^2)
    ok_g = np.isfinite(gfb_srca) & np.isfinite(g_nl)
    r2_g = 1.0 - np.sum((gfb_srca[ok_g] - g_nl[ok_g]) ** 2) / np.sum((gfb_srca[ok_g] - np.mean(gfb_srca[ok_g])) ** 2)
    #add pre-generated ar(1) ensemble to attenuated predictions and count reversals per member
    k_ens = np.array([
        count_3mo_reversals(g_nl + ar1_gfb[m], n_nl + ar1_nel[m])
        for m in range(n_ens)
    ])
    #calculate probability that the attenuated stochastic model produced >= K_obs reversals
    p_tc = np.mean(k_ens >= k_obs)
    #save/append results for the Tcrit step
    sweep_k_det.append(k_det)
    sweep_k_mean.append(np.mean(k_ens))
    sweep_p_val.append(p_tc)
    sweep_r2_gfb.append(r2_g)
    #print formatted diagnostics at every half degree step and every 0.2 deg inside the the 30-31.5 deg window
    if np.isclose((tc * 10) % 5, 0) or (30.0 <= tc <= 31.5 and np.isclose((tc * 10) % 2, 0)):
        print(f"T_crit = {tc:4.1f}°C | Det. Reversals = {k_det}/16 | Ens. Mean k = {np.mean(k_ens):.2f} "
              f"| P(k >= {k_obs}) = {p_tc:.4f} | GFB R^2 = {r2_g:.3f}")
#turning results into array
sweep_k_det  = np.array(sweep_k_det)
sweep_k_mean = np.array(sweep_k_mean)
sweep_p_val  = np.array(sweep_p_val)
sweep_r2_gfb = np.array(sweep_r2_gfb)

#Representative physiological threshold T_crit = 30.8°C for phase-space portrait
tc_opt = 30.8
gfb_nl_opt, _ = apply_thermal_attenuation(gfb_mm, gfb_dtr, gfb_tmax, gamma_gfb, beta_gfb, tc_opt, dt_s=0.3)
nel_nl_opt, _ = apply_thermal_attenuation(nel_mm, nel_dtr, nel_tmax, gamma_nel, beta_nel, tc_opt, dt_s=0.3)

#Figure: Phase space of Sr/Ca' of NEL and GFB
#select months where both bays have valid observed Sr/Ca' records
both_ok = np.isfinite(gfb_srca) & np.isfinite(nel_srca)
#broadcast deterministic pred (1, N_valid) + Ar(1) noise (2000, N_valid) for both models
ens_nel_lin = nel_lin_pred[None, both_ok] + ar1_nel[:, both_ok]
ens_gfb_lin = gfb_lin_pred[None, both_ok] + ar1_gfb[:, both_ok]
ens_nel_nl  = nel_nl_opt[None, both_ok] + ar1_nel[:, both_ok]
ens_gfb_nl  = gfb_nl_opt[None, both_ok] + ar1_gfb[:, both_ok]

#----2 Panel PHASE SPACE FIGURE--- Linear, AR(1) only, vs attenuated, nonlinear + AR(1) scenarios
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True, constrained_layout=True)

###Panel A: Unattenuated Linear PSM:###
ax1.scatter(ens_nel_lin.ravel()[::15], ens_gfb_lin.ravel()[::15], s=6, color="lightgray", alpha=0.35, label="95% Linear AR(1) Cloud")
ax1.plot(nel_srca[both_ok], gfb_srca[both_ok], color="black", lw=0.9, alpha=0.45)
ax1.scatter(nel_srca[both_ok], gfb_srca[both_ok], s=28, color="steelblue", alpha=0.8, label="Observed Normal Months")
ax1.plot(nel_lin_pred[both_ok], gfb_lin_pred[both_ok], color="navy", lw=1.4, linestyle="--", alpha=0.85, label="Linear Deterministic Trajectory")
#Highlighr 3-mo trajectore of 4-obs reversal summer peaks
colors_rev = ["crimson", "darkorange", "magenta", "purple"]
for idx_r, (yr_r, w_idx) in enumerate(zip(obs_rev_years, obs_rev_windows)):
    ax1.plot(nel_srca[w_idx], gfb_srca[w_idx], "-o", color=colors_rev[idx_r % 4], lw=2.2, ms=6,
             label=f"Reversal {yr_r-1}/{str(yr_r)[2:]}")
#plotting 1:1 line, where points above this line satisfy Sr/Ca' NEL > GFB (reversal)
lims = [-0.36, 0.34]
ax1.plot(lims, lims, "k:", lw=1.2, label="1:1 Line ($\\mathrm{Sr/Ca}'_{\\mathrm{NEL}} = \\mathrm{Sr/Ca}'_{\\mathrm{GFB}}$)")
ax1.set_xlim(lims)
ax1.set_ylim(lims)
ax1.set_xlabel("$\\mathrm{Sr/Ca}'_{\\mathrm{NEL}}$ (mmol/mol)")
ax1.set_ylabel("$\\mathrm{Sr/Ca}'_{\\mathrm{GFB}}$ (mmol/mol)")
ax1.set_title(f"A) Linear PSM Phase Space ($P(k\\geq{k_obs}) = {p_base:.3f}$)")
ax1.legend(loc="upper left", fontsize=7.8, frameon=True)
ax1.grid(True, alpha=0.3)

###Panel B: NonLinear Thermal Truncation Model###
#look up the ensemble p value corresponding to tcrit_opt (30.8 deg)
p_opt = sweep_p_val[np.argmin(np.abs(t_crit_grid - tc_opt))]
#plot clipped nonlinear AR(1) ensemble cloud, light pink
ax2.scatter(ens_nel_nl.ravel()[::15], ens_gfb_nl.ravel()[::15], s=6, color="mistyrose", alpha=0.45, label=f"Nonlinear AR(1) Cloud ($T_{{crit}}={tc_opt}^\\circ$C)")
#Replot observed trajectory, nonlinear deterministic loop (clipped near -.10 on gfb axis) and reversal summers
ax2.plot(nel_srca[both_ok], gfb_srca[both_ok], color="black", lw=0.9, alpha=0.45)
ax2.scatter(nel_srca[both_ok], gfb_srca[both_ok], s=28, color="steelblue", alpha=0.8, label="Observed Normal Months")
ax2.plot(nel_nl_opt[both_ok], gfb_nl_opt[both_ok], color="darkred", lw=1.4, linestyle="--", alpha=0.85, label="Nonlinear Deterministic Trajectory")
for idx_r, (yr_r, w_idx) in enumerate(zip(obs_rev_years, obs_rev_windows)):
    ax2.plot(nel_srca[w_idx], gfb_srca[w_idx], "-o", color=colors_rev[idx_r % 4], lw=2.2, ms=6)
ax2.plot(lims, lims, "k:", lw=1.2)
ax2.set_xlabel("$\\mathrm{Sr/Ca}'_{\\mathrm{NEL}}$ (mmol/mol)")
ax2.set_title(f"B) Nonlinear Truncation Phase Space ($P(k\\geq{k_obs}) = {p_opt:.3f}$)")
ax2.legend(loc="upper left", fontsize=7.8, frameon=True)
ax2.grid(True, alpha=0.3)
#save fig
plt.savefig("clasp410_part3_phase_space.png", dpi=200)
plt.show()


#------2 panel Figure Finding the ideal interval of attenuation for Tcrit that optimized our R2 of gfb and ksim------
#create 2 row, 1 column fig sharing x-axis (Tcrit) with automatic layout spacing
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.8), sharex=True, constrained_layout=True)

###Top Panel### Reveral probability P(k_sim >= k_obs) vs. Tcrit
#shade 30.0-31.5
ax1.axvspan(30.0, 31.5, color="gold", alpha=0.22, label="Literature Porites Thermal Threshold ($30.0–31.5^\\circ$C)")
ax1.plot(t_crit_grid, sweep_p_val, "-o", color="tab:red", lw=2, ms=4.5, label=f"Stochastic Ensemble $P(k_{{sim}} \\geq {k_obs})$")
ax1.axhline(0.05, color="black", linestyle="--", lw=1.1, label="$p = 0.05$ Significance Threshold")
ax1.axhline(p_base, color="gray", linestyle=":", lw=1.2, label=f"Unattenuated AR(1) Baseline ($p = {p_base:.3f}$)")
ax1.set_ylabel(f"Reversal Probability $P(k_{{sim}} \\geq {k_obs})$")
ax1.set_title("Part 3: Nonlinear Thermal Stress Threshold ($T_{\\mathrm{crit}}$) Sensitivity Sweep")
ax1.legend(loc="best", fontsize=8.5, frameon=True)
ax1.grid(True, alpha=0.3)

ax2_r = ax2.twinx()
l1 = ax2.plot(t_crit_grid, sweep_k_mean, "-s", color="tab:blue", lw=2, ms=4, label="Ensemble Mean Reversals ($\\bar{k}_{sim}$)")
l2 = ax2.step(t_crit_grid, sweep_k_det, where="mid", color="navy", lw=1.8, linestyle="--", label="Deterministic Reversals ($k_{det}$)")
l3 = ax2_r.plot(t_crit_grid, sweep_r2_gfb, "-^", color="tab:green", lw=1.8, ms=4, label="GFB Full-Record $R^2$")
ax2.axvspan(30.0, 31.5, color="gold", alpha=0.22)
ax2.axhline(k_obs, color="tab:red", linestyle=":", lw=1.2, label=f"Observed Reversals ($k_{{obs}} = {k_obs}$)")
ax2.set_xlabel("Physiological Thermal Stress Threshold $T_{\\mathrm{crit}}$ (°C)")
ax2.set_ylabel("Number of 3-Month Summer Reversals ($k$)")
ax2_r.set_ylabel("GFB Model Fidelity ($R^2$)", color="tab:green")
ax2_r.set_ylim(0.55, 0.85)

lines = l1 + l2 + l3
labels = [ln.get_label() for ln in lines]
ax2.legend(lines, labels, loc="center right", fontsize=8.5, frameon=True)
ax2.grid(True, alpha=0.3)

plt.savefig("clasp410_part3_tcrit_sweep.png", dpi=200)
plt.show()