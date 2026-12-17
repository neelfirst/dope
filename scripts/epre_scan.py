"""Is E_pre identifiable, or is it riding the V_c correlation?

Refits the model with E_pre pinned at a grid of values and reports held-out fit.
"""

import sys

from bupropion import calibrate
from bupropion.data import TEST_STUDIES, TRAIN_STUDIES, load_studies
from bupropion.params import preset

studies = load_studies()
grid = [0.0, 0.25, 0.5, 0.75, 0.9]
print(f"{'E_pre':>6} {'V_c':>9} {'V_c_app':>9} {'train AUC':>10} {'train Cmax':>11} "
      f"{'test AUC':>9} {'test Cmax':>10} {'test <2x':>9}")
for e in grid:
    calibrate.PARENT_KEYS = ("ka", "t_lag", "V_c_app", "k10", "k12", "k21")
    calibrate.JOINT_KEYS = calibrate.PARENT_KEYS + ("V_ohb", "V_thb", "V_ehb")
    p = calibrate.fit(studies, start=preset("marok").with_values(E_pre=e), verbose=False)
    tr = calibrate.report(calibrate.evaluate([studies[s] for s in TRAIN_STUDIES], p))
    te = calibrate.report(calibrate.evaluate([studies[s] for s in TEST_STUDIES], p))
    print(f"{e:6.2f} {p.V_c:9.1f} {p.V_c / (1 - e):9.1f} {tr['gmfe_auc']:10.3f} {tr['gmfe_cmax']:11.3f} "
          f"{te['gmfe_auc']:9.3f} {te['gmfe_cmax']:10.3f} "
          f"{te['within_2fold_auc']:4d}/{te['n_profiles']:<4d}", flush=True)
