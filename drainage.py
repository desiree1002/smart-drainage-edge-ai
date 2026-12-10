# all the functions for my drainage rig proof of concept

import random

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


#-----------------------------------------------------------------------
# Settings
# all of these are provisional, and will be changed after the pilot trials
#-----------------------------------------------------------------------

# THE RIG
CHANNEL_DEPTH_CM = 5.6                      # 112mm half-round gutter is about 56mm(5.6cm) deep
OVERFLOW_LEVEL_CM = CHANNEL_DEPTH_CM * 0.8  # 80% full "overflow" = 4.48cm
SENSOR_HEIGHT_CM = 15.0                     # distance from each HC-SR04 down to the empty channel
SENSOR_MIN_CM = 2.0                         # HC-SR04 datasheet range
SENSOR_MAX_CM = 400.0
PULSES_PER_LITRE_PER_MIN = 7.5              # YF-S201 datasheeT: pulses per second = 7.5 x 1L/min

# BLOCKAGE RULE
MIN_FLOW = 1.0                              # L/min - water must be flowing
MIN_GAP = 2.0                               # cm - upstream must be 2.0cm higher than downstream
MIN_RISE = 0.10                             # cm per sec - upstream must still be rising
BIG_GAP = 3.0                               # cm - a gap this big counts even if it has stopped rising
RISE_WINDOW = 10                            # seconds used to work out the rise
HOLD_TIME = 10                              # seconds all the conditions must be true in a row

# FILTER AND FORECAST
SMOOTH_WINDOW = 30                          # 30-second moving median cleans up noise and splashes
HORIZON = 30                                # predict 30 seconds ahead
LOOKBACK = 20                               # the trend line uses the last 20 seconds

CONDITIONS = ["clear", "high_inflow", "partial_blockage"]


#-----------------------------------------------------------------------
# 1. FAKE DATA
# not a real hydraulic model. It just writes the same CSV columns the 
# Raspberry Pi logger will write, with noise, splashes, bad echoes and
# missing rows, so I can test the rest of the code.
#-----------------------------------------------------------------------

def make_fake_trial(condition, seed, length=300):
    rng = np.random.default_rng(seed)

    flow = []          # L/min each second
    blockage = []      # 0 = clear drain, about 0.8 = blockage insert in place
    base_flow = rng.uniform(2.0, 3.0)

    blockage_start = None
    surge_start = None

    if condition == "partial_blockage":
        blockage_start = int(rng.integers(90, 140))
        blockage_size = rng.uniform(0.70, 0.85)
    if condition == "high_inflow":
        surge_start = int(rng.integers(80, 130))
        high_flow = rng.uniform(5.5, 7.0)

    # loop through every sec of the trial and work out the flow
    # and how blocked the drain is at that second
    for t in range(length):
        q = base_flow       # start with normal flow
        b = 0.0             # start with no blockage

        # heavy rain: flow ramps up over 15 seconds
        if surge_start is not None and t > surge_start:
            ramp = min((t - surge_start) / 15, 1)       # goes 0 -> 1, then stays at 1
            q = base_flow + (high_flow - base_flow) * ramp

        # blockage: after it starts, insert goes in over 5 seconds
        if blockage_start is not None and t > blockage_start:
            ramp = min((t - blockage_start) / 5, 1)
            b = blockage_size * ramp

        q = q * (1 + rng.normal(0, 0.03))        # pump wobble (about 3%)
        flow.append(q)
        blockage.append(b)

    # Depths move gradually towards a target level.
    # Blockage pushes upstream UP and downstream DOWN.
    # Heavy rain pushes BOTH up.
    up = []
    down = []

    # loop through every sec again and turn that second's
    # flow and blockage into an upstream and downstream depth
    for t in range(length):
        target_up = 0.9 * flow[t] ** 0.6 / (1 - 0.85 * blockage[t])
        target_down = 0.75 * flow[t] ** 0.6 * (1 - 0.8 * blockage[t])

        if t == 0:
            # first second: start right at the target
            up.append(target_up)
            down.append(target_down)
        else:
            # every other second: move part of the way from last second's depth
            # towards the target (water builds up, it doesnt jump)
            up.append(up[-1] + (target_up - up[-1]) / 12)
            down.append(down[-1] + (target_down - down[-1]) / 6)

        up[-1] = min(up[-1], CHANNEL_DEPTH_CM)    # cant go deeper than the gutter, will spill over

    rows = []

    # loop through again and turn the depths into what
    # the sensors would log (one CSV row per sec)
    for t in range(length):
        if rng.random() < 0.005:
            continue                               # 0.5% change: skip this row (droppped serial line)
        rows.append({"t_s": t, "dist_up_cm": fake_sensor(up[t], rng), 
                    "dist_down_cm": fake_sensor(down[t], rng), 
                    "flow_pulses": rng.poisson(PULSES_PER_LITRE_PER_MIN * flow[t]), })

    # answer key - used later for scoring, never shown to the blockage rule
    info = {"condition": condition, "blockage_onset_s": blockage_start,
            "surge_onset_s": surge_start, "seed": seed}
    return pd.DataFrame(rows), info

# what the HC-SR04 would read for a given water depth
def fake_sensor(depth, rng):
    distance = SENSOR_HEIGHT_CM - depth + rng.normal(0, 0.15)    # normal noise
    if rng.random() < 0.03:
        distance = distance - rng.uniform(1.5, 5.0)              # splash
    if rng.random() < 0.005:
        distance = float(rng.choice([0.5, 450.0]))               # impossible echo
    return round(distance, 2)


# ---------------------------------------------------------------------------
# 2. LOAD A TRIAL
# raw CSV columns:   t_s, dist_up_cm, dist_down_cm, flow_pulses
# clean columns:     t_s, h_up_cm, h_down_cm, q_in_lpm
# ---------------------------------------------------------------------------

def load_trial(csv_file):
    raw = pd.read_csv(csv_file)

    # loop through each column the file MUST have,
    # and stop with a clear error if one is missing
    for column in ["t_s", "dist_up_cm", "dist_down_cm", "flow_pulses"]:
        if column not in raw.columns:
            raise ValueError("CSV is missing the column " + column)

    # build a new clean table: sensor readings -> depths and flow
    clean = pd.DataFrame()
    clean["t_s"] = raw["t_s"].round().astype(int)               # whole seconds
    clean["h_up_cm"] = distance_to_depth(raw["dist_up_cm"])
    clean["h_down_cm"] = distance_to_depth(raw["dist_down_cm"])
    clean["q_in_lpm"] = raw["flow_pulses"] / PULSES_PER_LITRE_PER_MIN

    # put back any missing seconds as empty rows (NaN) so a gap stays a gap.
    every_second = pd.DataFrame({"t_s": range(clean["t_s"].min(), clean["t_s"].max() + 1)})
    clean = every_second.merge(clean, on="t_s", how="left")
    return clean

# water depth = sensor height - distance to the water
def distance_to_depth(distance):
    depth = SENSOR_HEIGHT_CM - distance
    # readings outside the datasheet range are impossible, so throw them away
    impossible = (distance < SENSOR_MIN_CM) | (distance > SENSOR_MAX_CM)
    depth[impossible] = np.nan
    depth[depth < 0] = 0          # just below the bed counts as empty
    return depth

# ---------------------------------------------------------------------------
# 3. SMOOTHING
# the window only looks BACKWARDS (last 30 s). The live system cannot see
# the future, so the offline test should not either.
# ---------------------------------------------------------------------------

def smooth(trial):
    smoothed = trial.copy()      # copy so the raw data is not changed

    # loop through each sensor column and replace every value with
    # the median of the last SMOOTH_WINDOW seconds
    for column in ["h_up_cm", "h_down_cm", "q_in_lpm"]:
        smoothed[column] = trial[column].rolling(SMOOTH_WINDOW, min_periods=1).median()

    return smoothed

# ---------------------------------------------------------------------------
# 4. BLOCKAGE RULE
# Warn only if ALL of these are true for HOLD_TIME seconds in a row:
#   - flow >= MIN_FLOW
#   - gap = upstream - downstream >= MIN_GAP
#   - upstream rising >= MIN_RISE   OR   gap >= BIG_GAP
# Heavy rain raises both depths, so the gap stays small -> no warning.
# A blockage raises upstream and lowers downstream, so the gap grows -> warning.
# ---------------------------------------------------------------------------

def check_blockage(trial):
    # turn the columns into plain lists so I can use them by second: up[i]
    up = list(trial["h_up_cm"])
    down = list(trial["h_down_cm"])
    flow = list(trial["q_in_lpm"])

    warnings = []         # true/false for every second
    seconds_true = 0      # how long the conditions have been true in a row

    # loop through every second of the trial and decide if
    # the blockage warning should be ON at that second
    for i in range(len(up)):
        gap = up[i] - down[i]

        # how fast upstream is rising (cm per second) over the last RISE_WINDOW seconds
        if i >= RISE_WINDOW:
            rise = (up[i] - up[i - RISE_WINDOW]) / RISE_WINDOW
        else:
            rise = 0      # not enough data yet

        # any missing reading (NaN) makes these comparisons False,
        # so missing data can never cause a warning.
        all_true = flow[i] >= MIN_FLOW and gap >= MIN_GAP and (rise >= MIN_RISE or gap >= BIG_GAP)

        # count how many seconds in a row the conditions have held
        if all_true:
            seconds_true = seconds_true + 1
        else:
            seconds_true = 0        # one bad second resets the count

        warnings.append(seconds_true >= HOLD_TIME)

    return warnings

    # ---------------------------------------------------------------------------
# 5. TREND FORECAST (the simple baseline the Random Forest has to beat)
# fit a straight line through the last LOOKBACK seconds of upstream depth
# and carry it on HORIZON seconds into the future.
# ---------------------------------------------------------------------------

def trend_forecast(depths):
    depths = list(depths)
    forecasts = []

    # loop through every second and make a forecast of what the
    # depth will be HORIZON seconds after that second
    for i in range(len(depths)):
        if i < LOOKBACK - 1:
            forecasts.append(np.nan)            # not enough data yet
            continue

        recent = depths[i - LOOKBACK + 1: i + 1]     # the last LOOKBACK seconds, up to now
        if any(np.isnan(recent)):
            forecasts.append(np.nan)            # gap in the data - don't guess
            continue

        times = list(range(LOOKBACK))                     # 0, 1, 2 ... 19
        slope, intercept = np.polyfit(times, recent, 1)   # best straight line
        now = times[-1]
        forecasts.append(intercept + slope * (now + HORIZON))   # carry the line on

    return forecasts


# ---------------------------------------------------------------------------
# 6. RANDOM FOREST (preview only - proper tuning is in Semester 2)
# Inputs: depths and flow now, 1, 2, 5, 10 and 20 seconds ago, plus the gap
# and the rise. Target: upstream depth HORIZON seconds from now.
# ---------------------------------------------------------------------------

LAGS = [0, 1, 2, 5, 10, 20]      # how many seconds back to look


def make_features(trial):
    # built ONE trial at a time so no trial borrows data from another trial.
    table = pd.DataFrame()

    # loop through each lag and add columns for what the sensors
    # read that many seconds ago (e.g. up_5 = upstream depth 5 s ago)
    for lag in LAGS:
        table["up_" + str(lag)] = trial["h_up_cm"].shift(lag)
        table["down_" + str(lag)] = trial["h_down_cm"].shift(lag)
        table["flow_" + str(lag)] = trial["q_in_lpm"].shift(lag)

    table["gap"] = trial["h_up_cm"] - trial["h_down_cm"]
    table["rise"] = (trial["h_up_cm"] - trial["h_up_cm"].shift(10)) / 10
    table["target"] = trial["h_up_cm"].shift(-HORIZON)     # the answer we want to predict
    return table


def train_random_forest(training_trials):
    # make a feature table for each training trial, then stack them into one big table
    tables = [make_features(trial) for trial in training_trials]
    data = pd.concat(tables).dropna()      # drop rows with any missing value

    X = data.drop(columns="target")        # inputs
    y = data["target"]                     # answers
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42)
    model.fit(X, y)
    return model


def rf_forecast(model, trial):
    X = make_features(trial).drop(columns="target")
    forecasts = model.predict(X.fillna(0))       # predict every second in one go

    # rows with a missing input are not real predictions, so blank them out
    has_missing = X.isna().any(axis=1).to_numpy()
    forecasts[has_missing] = np.nan
    return list(forecasts)

# ---------------------------------------------------------------------------
# 7. TRAIN / TEST SPLIT AND SCORING
# ---------------------------------------------------------------------------

def split_trials(info_table, test_per_condition=3, seed=42):
    """Split by WHOLE trial, never by row. Rows one second apart are nearly
    the same, so mixing rows of one trial into both sets would be cheating."""
    picker = random.Random(seed)
    train = []
    test = []

    # loop through each condition so the test set gets the same number
    # of clear, heavy rain and blockage trials
    for condition in CONDITIONS:
        ids = list(info_table[info_table["condition"] == condition]["trial_id"])
        chosen = picker.sample(ids, test_per_condition)     # pick 3 at random for testing

        # loop through every trial of this condition and put it in test or train
        for trial_id in ids:
            if trial_id in chosen:
                test.append(trial_id)
            else:
                train.append(trial_id)

    return train, test


def score_blockage(times, warnings, condition, onset):
    """Returns (false_warning, missed, delay_in_seconds)."""
    if condition != "partial_blockage":
        return any(warnings), False, None       # no blockage here, so any warning is a false one

    false_warning = False

    # loop through every second, looking for the first warning
    for t, w in zip(times, warnings):
        if w and t < onset:
            false_warning = True                # warned before the insert went in
        if w and t >= onset:
            return false_warning, False, t - onset     # warned after the insert went in, so not a missed warning

    return false_warning, True, None            # never warned = missed


def score_forecast(times, true_depths, forecasts):
    """Returns (mean_abs_error, false_warning, missed, lead_time)."""
    times = list(times)
    true_depths = list(true_depths)

    # error: forecast made at second i is compared with the depth at i + HORIZON
    errors = []

    # loop through every forecast that has a real answer 30 s later
    # and measure how far off it was
    for i in range(len(forecasts) - HORIZON):
        actual = true_depths[i + HORIZON]
        if not np.isnan(forecasts[i]) and not np.isnan(actual):
            errors.append(abs(forecasts[i] - actual))

    overflow_time = first_time_above(times, true_depths)    # when it really overflowed
    warning_time = first_time_above(times, forecasts)       # when the forecast said it would

    if overflow_time is None:                   # no real overflow in this trial
        return np.mean(errors), warning_time is not None, False, None
    if warning_time is None or warning_time > overflow_time:
        return np.mean(errors), False, True, None          # warned too late or never = missed
    return np.mean(errors), False, False, overflow_time - warning_time


def first_time_above(times, depths):
    # loop through every second and return the first one at or above the overflow level
    for t, d in zip(times, depths):
        if d >= OVERFLOW_LEVEL_CM:
            return t
    return None