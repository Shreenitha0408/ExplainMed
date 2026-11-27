import numpy as np
import pandas as pd

from explainmed.data import box_mask
from explainmed.metrics import (bootstrap_ci, energy_in_region, expected_calibration_error, iou_at_threshold,
                                pointing_game, threshold_youden)


def test_pointing_game_hit_and_miss():
    cam = np.zeros((10, 10)); cam[2, 3] = 1.0
    region = np.zeros((10, 10), bool); region[1:4, 2:5] = True
    assert pointing_game(cam, region) == 1.0
    cam2 = np.zeros((10, 10)); cam2[8, 8] = 1.0
    assert pointing_game(cam2, region) == 0.0


def test_energy_uniform_equals_area_fraction():
    region = np.zeros((20, 20), bool); region[:5] = True
    assert np.isclose(energy_in_region(np.ones((20, 20)), region), 0.25)


def test_iou_perfect_match():
    region = np.zeros((8, 8), bool); region[2:5, 2:5] = True
    assert np.isclose(iou_at_threshold(region.astype(float), region), 1.0)


def test_box_mask_rescales():
    boxes = pd.DataFrame({"x": [128.0], "y": [0.0], "width": [128.0], "height": [256.0]})
    m = box_mask(boxes, src_size=256, out_size=224)
    assert m.shape == (224, 224)
    assert np.isclose(m.mean(), 0.5, atol=0.01)


def test_youden_separable():
    y = np.array([0, 0, 0, 1, 1, 1]); p = np.array([.1, .2, .3, .7, .8, .9])
    t = threshold_youden(y, p)
    assert 0.3 < t <= 0.7


def test_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400); p = np.clip(y * 0.4 + rng.random(400) * 0.6, 0, 1)
    r = bootstrap_ci(y, p, 0.5, n_boot=200)
    assert r["auroc"]["lo"] <= r["auroc"]["value"] <= r["auroc"]["hi"]


def test_ece_perfectly_calibrated():
    p = np.repeat([0.2, 0.8], 1000)
    y = np.concatenate([np.r_[np.ones(200), np.zeros(800)], np.r_[np.ones(800), np.zeros(200)]])
    assert expected_calibration_error(y, p) < 1e-9


def test_auto_category_order():
    from explainmed.audit import auto_category
    cam = np.zeros((10, 10)); cam[5, 5] = 1
    lung = np.zeros((10, 10), bool); lung[3:8, 3:8] = True
    box = np.zeros((10, 10), bool); box[5, 5] = True
    assert auto_category(cam, lung, box) == "A_on_target"
    assert auto_category(cam, lung, None) == "B_in_lung"
    cam2 = np.zeros((10, 10)); cam2[0, 0] = 1
    assert auto_category(cam2, lung, box) == "C_outside_lung"
