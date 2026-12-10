# run with:   pytest

# the tests marked "BDD" match the scenarios in features/blockage_warning.feature
# one for one, written as Given / When / Then.

import io

import numpy as np
import pandas as pd
import pytest

import drainage as d

# build a clean trial from simple lists (one value per second)
# this skips the CSV loading so I can test the blockage rule on its own
# with depths ichoose myself
def make_trial(flow, up, down):
    return pd.DataFrame({
        "t_s": range(len(up)),
        "h_up_cm": up,
        "h_down_cm": down,
        "q_in_lpm": [flow] * len(up),
    })



# second of the first warning, or None if there was none
def first_warning(warnings):
    # loop through every second and return the first one where the warning is on
    for t, w in enumerate(warnings):
        if w:
            return t
    return None



# ---------------------loading --------------------------------

# checks load_trial converts sensor distance into water depth
# (sensor height - distance) and flow pulses into L/min (pulses / 7.5)
def test_distance_is_turned_into_depth_and_pulses_into_flow():
    csv = io.StringIO("t_s,dist_up_cm,dist_down_cm,flow_pulses\n0,13.0,14.0,15\n")
    trial = d.load_trial(csv)
    assert trial["h_up_cm"][0] == 2.0        # 15 - 13
    assert trial["h_down_cm"][0] == 1.0      # 15 - 14
    assert trial["q_in_lpm"][0] == 2.0       # 15 pulses / 7.5

# checks a reading outside the HC-SR04 range (2-400 cm) is thrown away
# and becomes NaN (missing) instead of a wrong depth
def test_impossible_sensor_reading_becomes_missing():
    csv = io.StringIO("t_s,dist_up_cm,dist_down_cm,flow_pulses\n0,450,14.0,15\n")
    trial = d.load_trial(csv)
    assert np.isnan(trial["h_up_cm"][0])

# checks that if a second is missing from the CSV (dropped serial line),
# load_trial puts it back as an empty row so the timing stays correct
def test_missing_second_is_kept_as_a_gap():
    csv = io.StringIO("t_s,dist_up_cm,dist_down_cm,flow_pulses\n0,13,14,15\n2,13,14,15\n")
    trial = d.load_trial(csv)
    assert list(trial["t_s"]) == [0, 1, 2]
    assert np.isnan(trial["h_up_cm"][1])

# checks that if a column is missing from the CSV, load_trial raises an error
def test_missing_column_is_an_error():
    csv = io.StringIO("t_s,dist_up_cm,flow_pulses\n0,13,15\n")
    with pytest.raises(ValueError):
        d.load_trial(csv)



# ---------------------------------smoothing-----------------------------------------------------------

# checks that a single splash spike is removed by the smoothing function
def test_smoothing_removes_a_single_splash():
    up = [2.0] * 20
    up[10] = 7.0                               # one splash spike
    smoothed = d.smooth(make_trial(2.5, up, [1.5] * 20))
    assert smoothed["h_up_cm"][10] == 2.0


# ---------------------BDD: blockage warning scenarios --------------------------------

# clear drain, normal flow => no blockage warning
def test_bdd_clear_drain_in_normal_flow():
    # given water flows at 2.5L/min and depths are 1.6 / 1.3cm for 60s
    trial = make_trial(2.5, [1.6] * 60, [1.3] * 60)
    # When the blockage rule is applied
    warnings = d.check_blockage(trial)
    # Then no blockage warning is raised
    assert not any(warnings)

# heavy rain, clear drain => no blockage warning
def test_bdd_heavy_rain_in_a_clear_drain():
    # given heavy flow (6.5 L/min) and both depths raised for 60s
    trial = make_trial(6.5, [2.8] * 60, [2.3] * 60)
    # when the blockage rule is applied / then no warning is raised
    assert not any(d.check_blockage(trial))

# partial blockage, water backs up => warning 9 seconds after the depths change.
# checks the HOLD_TIME counter is exactly 10 seconds.
def test_bdd_partial_blockage_backs_water_up():
    # depths normal for 30s, then upstream 5.0 and downstream 0.6 for 30s
    trial = make_trial(3.0, [1.6] * 30 + [5.0] * 30, [1.3] * 30 + [0.6] * 30)
    warnings = d.check_blockage(trial)
    # change happens at second 30, the 10th second in a row is second 39
    assert first_warning(warnings) == 30 + 9

# short splashes of water (3 seconds) => no warning.
# 3 seconds is less than the HOLD_TIME of 10 seconds, so the warning should not be raised.
def test_bdd_short_splash_does_not_warn():
    up = [1.6] * 60
    # loop through seconds 20, 21 and 22 and add a 5cm splash to each (3sec splash)
    for i in range(20, 23):
        up[i] = up[i] + 5.0
    trial = make_trial(2.5, up, [1.3] * 60)
    assert not any(d.check_blockage(trial))

# pump is off, but the depths look like a blockage => no warning.
def test_bdd_pump_off_does_not_warn():
    # given the pump is off (0.0 L/min) and water backs up to 5cm for 60s
    trial = make_trial(0.0, [5.0] * 60, [0.6] * 60)
    assert not any(d.check_blockage(trial))


# ----------------------forecast and scoring----------------------------------
# checks that when the depth rises in a perfect straight line, the trend forecast
# predicts it correctly 30 s ahead, and returns NaN until it has enough data.
def test_trend_forecast_follows_a_straight_line():
    depths = [0.1 * t for t in range(40)]      # rising 0.1cm every second
    forecast = d.trend_forecast(depths)
    # at second 25 the line is at 2.5, so 30 s later it should be 5.5
    assert forecast[25] == pytest.approx(5.5)
    assert np.isnan(forecast[0])               # not enough data yet

# checks split_trials gives 21 training trials and 9 test trials, and that no trial is in both sets.
def test_split_keeps_whole_trials_apart():
    info = pd.DataFrame({ "trial_id": ["T" + str(i).zfill(2) for i in range(1, 31)], 
                          "condition": [c for c in d.CONDITIONS for _ in range(10)],})
    train, test = d.split_trials(info)
    assert len(train) == 21 and len(test) == 9
    assert set(train).isdisjoint(test)          # no trial is in both

# checks score_blockage counts a missed blockage, and does not count a false warning, and returns None for the delay.
def test_missed_blockage_is_counted():
    false_warning, missed, delay = d.score_blockage([0, 1, 2], [False, False, False], "partial_blockage", 1)
    assert missed and not false_warning and delay is None