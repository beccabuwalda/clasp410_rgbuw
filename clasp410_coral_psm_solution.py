'''
Step 0: upload packages, empty python lists for holding columns from csv, raw data csv, and packages
'''
import os
import csv
import numpy as np
import matplotlib.pyplot as plt

 # Locate the folder where this Python script is saved
folder_path = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(folder_path, "magnetic_island_paired_corals.csv")

#setting a random seed, that way every time we do a random "draw" like in our original wildfire lab, it stays reproducible
np.random.seed(67)

# Define empty lists BEFORE opening the file
dates    = []
years    = []
months   = []
t_dec    = []
gfb_srca = []
nel_srca = []
gfb_mm   = []
nel_mm   = []
gfb_dtr  = []
nel_dtr  = []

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
def get_annual_malleable_extremes(series_1d, years, months, t_dec, invert=False):
    """
    Southern Hemisphere (Magnetic Island) malleable 3-month seasonal extremes:
      - Summer window: Nov-Dec of year y through Jan-Apr of year y+1
      - Winter window: May-Oct of year y
    Set invert=True for Sr/Ca (lowest = warmest summer, highest = coldest winter).
    Set invert=False for MM and DTR (highest = warmest summer, lowest = coldest winter).
    """
    n = len(series_1d)
    rolling_3mo = np.full(n, np.nan)

    # 1. Centered 3-month rolling average
    for t in range(n):
        window = series_1d[max(0, t - 1) : min(n, t + 2)]
        if np.sum(np.isfinite(window)) >= 2:
            rolling_3mo[t] = np.nanmean(window)

    # 2. Extract annual summer peak and winter trough for 1996/97 through 2011/12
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

def enforce_joint_season_eligibility(gfb_season_vals, nel_season_vals):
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
#making sure all series are centered about mean = 0
print(f"GFB Sr/Ca Anom Mean : {np.mean(gfb_srca[valid_gfb]):.2e}")
print(f"GFB MM Anom Mean    : {np.mean(gfb_mm[valid_gfb]):.2e}")
print(f"GFB DTR Anom Mean   : {np.mean(gfb_dtr[valid_gfb]):.2e}")
print(f"NEL Sr/Ca Anom Mean : {np.mean(nel_srca[valid_nel]):.2e}")
print(f"NEL MM Anom Mean    : {np.mean(nel_mm[valid_nel]):.2e}")
print(f"NEL DTR Anom Mean   : {np.mean(nel_dtr[valid_nel]):.2e}")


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
nel_pred_full = np.where(valid_nel, c_nel_full[0] * nel_mm + c_nel_full[1] * gfb_dtr, np.nan)

#3-mo seasonal extremes for modeled Sr/Ca' and Enforced Joint Elgibility (reasonable non-NaN data in both gfb and nel)
gfb_pred_mm_sum, _, gfb_pred_mm_win, _     = get_annual_malleable_extremes(gfb_pred_mm, years, months, t_dec, invert=True)
nel_pred_mm_sum, _, nel_pred_mm_win, _     = get_annual_malleable_extremes(nel_pred_mm, years, months, t_dec, invert=True)
gfb_pred_mm_sum, nel_pred_mm_sum           = enforce_joint_season_eligibility(gfb_pred_mm_sum, nel_pred_mm_sum)
gfb_pred_mm_win, nel_pred_mm_win           = enforce_joint_season_eligibility(gfb_pred_mm_win, nel_pred_mm_win)

gfb_pred_full_sum, _, gfb_pred_full_win, _ = get_annual_malleable_extremes(gfb_pred_full, years, months, t_dec, invert=True)
nel_pred_full_sum, _, nel_pred_full_win, _ = get_annual_malleable_extremes(nel_pred_full, years, months, t_dec, invert=True)
gfb_pred_full_sum, nel_pred_full_sum       = enforce_joint_season_eligibility(gfb_pred_full_sum, nel_pred_full_sum)
gfb_pred_full_win, nel_pred_full_win       = enforce_joint_season_eligibility(gfb_pred_full_win, nel_pred_full_win)

'''
CREATING STOCHASTIC ENSEMBLE N = 10,000 WHITE AND RED NOISE: DO THEY EXPLAIN REVERSAL SUMMERS?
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
1b. Creating Noise Simulation Parameters
'''
#1D residual arrays
res_gfb = gfb_srca - gfb_pred_full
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
1c. N = 10,000 STOCHASTIC ENSEMBLES ---> WHITE VS. RED AR(1) NOISE CONTRIBUTIONS TO SR/CA EXPRESSION IN SUMMER PEAK REVERSALS
'''
#Counting the number of peak reversals (nel > gfb in 3-mo summer mean anom Sr/Ca) there are in record
obs_diff_sum = gfb_srca_sum - nel_srca_sum
pred_mm_diff_sum = gfb_pred_mm_sum - nel_pred_mm_sum
pred_full_diff_sum = gfb_pred_full_sum - nel_pred_full_sum 

valid_seasons = np.isfinite(obs_diff_sum)
n_season = int(np.sum(valid_seasons))

obs_reversals = int(np.sum(obs_diff_sum[valid_seasons] > 0))
pred_mm_reversals = int(np.sum(pred_mm_diff_sum[valid_seasons] > 0))
pred_full_reversals = int(np.sum(pred_full_diff_sum[valid_seasons] > 0))

#Simulating N = 10,000 continous realizations (randomly) over M = 204 months
rng = np.random.default_rng(67) #random number generator
M = len(t_dec) #here we pass our time interval in months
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

#apply loop through time sinze red noise has memory and will infleunce +1 month
for t in range(1, M):
    red_gfb[t, :] = phi_gfb*red_gfb[t-1,:] + eps_gfb[t, :]
    red_nel[t, :] = phi_nel * red_nel[t-1,:] + eps_nel[t, :]

#add deterministic SST+DTR signal + noise, THEN project observed NaN masks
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

#Code Check #2:
chk_gfb = valid_gfb & np.isfinite(gfb_pred_full)
chk_nel = valid_nel & np.isfinite(nel_pred_full)

tol_gfb = 2 * std_res_gfb/np.sqrt(N)
tol_nel = 2 * std_res_nel/np.sqrt(N)

print("\n--- Code Check #2: Ensemble N = 10,000 Mean and Std. Dev. Convergence ---")
for label, Y_g, Y_n in [("Model A (White Noise)", Y_white_gfb, Y_white_nel),
                        ("Model B (Red AR(1))  ", Y_red_gfb, Y_red_nel)]:
    err_g = np.abs(np.mean(Y_g[chk_gfb, :], axis=1) - gfb_pred_full[chk_gfb])
    err_n = np.abs(np.mean(Y_n[chk_nel, :], axis=1) - nel_pred_full[chk_nel])

    pct_in_g = 100.0 * np.mean(err_g <= tol_gfb)
    pct_in_n = 100.0 * np.mean(err_n <= tol_nel)

    emp_std_g = np.mean(np.std(Y_g[chk_gfb, :], axis=1, ddof=1))
    emp_std_n = np.mean(np.std(Y_n[chk_nel, :], axis=1, ddof=1))

    print(f"{label} -> GFB: {pct_in_g:.1f}% months within ±2*SE ({tol_gfb:.5f}), "
          f"mean_err={np.mean(err_g):.5f}, mean_std={emp_std_g:.4f} (target={std_res_gfb:.4f})")
    print(f"{label} -> NEL: {pct_in_n:.1f}% months within ±2*SE ({tol_nel:.5f}), "
          f"mean_err={np.mean(err_n):.5f}, mean_std={emp_std_n:.4f} (target={std_res_nel:.4f})")

##adding growth parameters as a function to the Sr/Ca model-- Does growth truncation explain reversal summers better?
with open("magnetic_corals_growth_params.csv", mode="r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        growth_years.append(int(row["year"]))
        gfb_calc.append(float(row["gfb_calc"]))
        gfb_ext.append(float(row["gfb_ext"]))
        gfb_den.append(float(row["gfb_den"]))
        nel_calc.append(float(row["nel_calc"]))
        nel_ext.append(float(row["nel_ext"]))
        nel_den.append(float(row["nel_den"]))

growth_years = np.array(growth_years, dtype=int)
gfb_calc = np.array(gfb_calc, dtype=float)
gfb_ext  = np.array(gfb_ext, dtype=float)
gfb_den  = np.array(gfb_den, dtype=float)
nel_calc = np.array(nel_calc, dtype=float)
nel_ext  = np.array(nel_ext, dtype=float)
nel_den  = np.array(nel_den, dtype=float)

print(f"Loaded {len(growth_years)} annual growth records ({growth_years[0]}–{growth_years[-1]})")
