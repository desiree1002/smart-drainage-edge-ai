# Smart Drainage: Blockage Detection and Overflow Warning

Final Year Project, BSc Computer Science, ATU Donegal.

A low-cost, offline benchtop drainage system. Two HC-SR04 depth sensors and a YF-S201 flow meter are read by a BBC micro:bit and processed on a Raspberry Pi 4. It does two jobs:

- **Blockage detection (rule):** a blockage raises upstream water and lowers downstream water, while heavy rain in a clear drain raises both.
- **Overflow warning (ML):** a Random Forest predicts upstream depth 30 s ahead and is compared against a simple linear-trend baseline.

## Status
Semester 1 proof of concept. The pipeline runs on **simulated data**, and each sensor has been checked on its own. The benchtop rig, 30 real trials and the final model are built in Semester 2 (see the project board).

## Files
| File | What it does |
|---|---|
| `drainage.py` | All pipeline functions: load, smooth, blockage rule, trend forecast, Random Forest, scoring |
| `run_demo.py` | Runs the whole pipeline on 30 trials and writes results to `outputs/` |
| `test_drainage.py` | 8 unit tests + 5 BDD tests |
| `features/blockage_warning.feature` | BDD scenarios in plain English |
| `data/sim/` | Simulated trials in the same CSV format the real rig will produce |

## How to run
```bash
pip install -r requirements.txt
pytest -v
python run_demo.py
```

## PoC results (simulated data only)
| Method | MAE (cm) | False warnings | Missed | Avg warning time (s) |
|---|---|---|---|---|
| Linear trend | 0.291 | 2 | 0 | 12.0 |
| Random Forest | 0.195 | 2 | 0 | 18.0 |

These numbers come from simulated data and say nothing yet about real behaviour.
