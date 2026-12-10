
# runs the whole proof of concept from start to finish:
#   make 30 fake trials -> load -> smooth -> blockage rule -> forecasts -> results
#
# Run it with:   python run_demo.py
# when the real rig is built, put the real CSVs in DATA_FOLDER and it uses those instead.

import os

import matplotlib
matplotlib.use("Agg")            # save pictures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import drainage as d

DATA_FOLDER = "data/sim"
OUTPUT_FOLDER = "outputs"
TRIALS_PER_CONDITION = 10

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# Step 1: make the fake trials (only if there is no data yet) ------------------------------
if not os.path.exists(DATA_FOLDER + "/trials.csv"):
    print("No data found, making 30 fake trials...")
    os.makedirs(DATA_FOLDER + "/raw", exist_ok=True)
    info_rows = []
    number = 0

    # loop through each condition, and make 10 trials of each
    for condition in d.CONDITIONS:
        for i in range(TRIALS_PER_CONDITION):
            number = number + 1
            trial_id = "T" + str(number).zfill(2)          # T01, T02, ...
            raw, info = d.make_fake_trial(condition, seed=2026 + number)
            raw.to_csv(DATA_FOLDER + "/raw/" + trial_id + ".csv", index=False)
            info["trial_id"] = trial_id
            info_rows.append(info)

    pd.DataFrame(info_rows).to_csv(DATA_FOLDER + "/trials.csv", index=False)

info_table = pd.read_csv(DATA_FOLDER + "/trials.csv")


# Step 2: load and smooth every trial ------------------------------------------------
raw_trials = {}
smooth_trials = {}

# loop through every trial ID and keep both a raw and a smoothed copy
for trial_id in info_table["trial_id"]:
    raw_trials[trial_id] = d.load_trial(DATA_FOLDER + "/raw/" + trial_id + ".csv")
    smooth_trials[trial_id] = d.smooth(raw_trials[trial_id])


# Step 3: blockage rule on raw data AND smoothed data ----------------------------------
print("\nBLOCKAGE RULE (all 30 trials)")
results = []

# loop through both versions of the data so I can compare raw vs smoothed
for version, trials in [("raw", raw_trials), ("smoothed", smooth_trials)]:
    false_warnings = 0
    missed = 0
    delays = []

    # loop through every trial, run the rule and score it
    for index, row in info_table.iterrows():
        trial = trials[row["trial_id"]]
        warnings = d.check_blockage(trial)
        f, m, delay = d.score_blockage(trial["t_s"], warnings, row["condition"], row["blockage_onset_s"])
        if f:
            false_warnings += 1
        if m:
            missed += 1
        if delay is not None:
            delays.append(delay)

    print(f"  {version:9}  false warnings: {false_warnings}   missed: {missed}   "
          f"average delay: {np.mean(delays):.1f} s   worst delay: {max(delays):.0f} s")
    results.append({"data": version, "false_warnings": false_warnings, "missed": missed,
                    "mean_delay_s": round(np.mean(delays), 1), "max_delay_s": max(delays)})

pd.DataFrame(results).to_csv(OUTPUT_FOLDER + "/blockage_summary.csv", index=False)


# ---- Step 4: forecasts, tested on 9 trials the model never saw -------------
train_ids, test_ids = d.split_trials(info_table)
print(f"\nFORECAST {d.HORIZON} s ahead, overflow level {d.OVERFLOW_LEVEL_CM:.2f} cm")
print(f"  trained on {len(train_ids)} trials, tested on {len(test_ids)}: {', '.join(test_ids)}")

model = d.train_random_forest([smooth_trials[t] for t in train_ids])

forecasts = {"trend": {}, "random_forest": {}}

# loop through every test trial and make both kinds of forecast
for trial_id in test_ids:
    trial = smooth_trials[trial_id]
    forecasts["trend"][trial_id] = d.trend_forecast(trial["h_up_cm"])
    forecasts["random_forest"][trial_id] = d.rf_forecast(model, trial)

results = []

# loop through both forecast methods and score each one
for method in ["trend", "random_forest"]:
    errors = []
    false_warnings = 0
    missed = 0
    lead_times = []

    # Loop through every test trial and score this method on it
    for trial_id in test_ids:
        trial = smooth_trials[trial_id]
        mae, f, m, lead = d.score_forecast(trial["t_s"], trial["h_up_cm"], forecasts[method][trial_id])
        errors.append(mae)
        if f:
            false_warnings += 1
        if m:
            missed += 1
        if lead is not None:
            lead_times.append(lead)

    print(f"  {method:14} average error: {np.mean(errors):.3f} cm   false warnings: {false_warnings}   "
          f"missed: {missed}   average warning time: {np.mean(lead_times):.1f} s")
    results.append({"method": method, "MAE_cm": round(np.mean(errors), 3),
                    "false_warnings": false_warnings, "missed": missed,
                    "mean_lead_time_s": round(np.mean(lead_times), 1)})

pd.DataFrame(results).to_csv(OUTPUT_FOLDER + "/forecast_summary.csv", index=False)


# ---- Step 5: two graphs for the report -------------------------------------

# Graph 1: one blockage trial, raw vs smoothed, with the warning shaded
row = info_table[info_table["condition"] == "partial_blockage"].iloc[0]
raw = raw_trials[row["trial_id"]]
smoothed = smooth_trials[row["trial_id"]]
warnings = d.check_blockage(smoothed)

plt.figure(figsize=(10, 4))
plt.plot(raw["t_s"], raw["h_up_cm"], color="lightblue", label="upstream raw")
plt.plot(smoothed["t_s"], smoothed["h_up_cm"], color="blue", label="upstream smoothed")
plt.plot(raw["t_s"], raw["h_down_cm"], color="peachpuff", label="downstream raw")
plt.plot(smoothed["t_s"], smoothed["h_down_cm"], color="orange", label="downstream smoothed")
plt.axvline(row["blockage_onset_s"], color="purple", linestyle="--", label="blockage inserted")
plt.fill_between(smoothed["t_s"], 0, d.CHANNEL_DEPTH_CM, where=warnings, color="red", alpha=0.2,
                 label="BLOCKAGE_WARNING")
plt.xlabel("time (s)")
plt.ylabel("depth (cm)")
plt.title("Trial " + row["trial_id"] + " (partial blockage)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER + "/fig_blockage_trial.png", dpi=150)
plt.close()

# Graph 2: forecasts on one test trial with a blockage
trial_id = [t for t in test_ids if t in list(info_table[info_table["condition"] == "partial_blockage"]["trial_id"])][0]
trial = smooth_trials[trial_id]
plt.figure(figsize=(10, 4))
plt.plot(trial["t_s"], trial["h_up_cm"], color="black", linewidth=2, label="real upstream depth")
# a forecast made at time t is about time t + HORIZON, so shift it right to line up
plt.plot(trial["t_s"] + d.HORIZON, forecasts["trend"][trial_id], color="orange", label="trend forecast")
plt.plot(trial["t_s"] + d.HORIZON, forecasts["random_forest"][trial_id], color="blue", label="random forest forecast")
plt.axhline(d.OVERFLOW_LEVEL_CM, color="red", linestyle=":", label="overflow level")
plt.xlabel("time (s)")
plt.ylabel("depth (cm)")
plt.title("Test trial " + trial_id + ": " + str(d.HORIZON) + " s ahead forecasts")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUTPUT_FOLDER + "/fig_forecast_trial.png", dpi=150)
plt.close()

print("\nResults and graphs saved in the " + OUTPUT_FOLDER + " folder")


print("\nResults and graphs saved in the " + OUTPUT_FOLDER + " folder")
