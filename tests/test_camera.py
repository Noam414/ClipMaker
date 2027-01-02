"""The editor-like camera (D-084): stand still, short eased moves, cuts for long ways."""
import numpy as np
import pytest

from clipmaker.reframe import CUT_SHARE, MOVE_S, camera_keys

FPS, CROP, FRAME = 4.0, 608, 1920


def keys_for(centers, cuts=(), size=150.0):
    n = len(centers)
    times = [(i + 0.5) / FPS for i in range(n)]
    sizes = [None if c is None else size for c in centers]
    return camera_keys(0.0, n / FPS, times, centers, sizes, CROP, FRAME, cuts), times


def at(keys, t):
    return float(np.interp(t, [k[0] for k in keys], [k[1] for k in keys]))


def speeds(keys):
    return [(b[0] - a[0], abs(b[1] - a[1])) for a, b in zip(keys, keys[1:]) if abs(b[1] - a[1]) > 1]


def test_small_movements_leave_the_camera_still():
    rng = np.random.default_rng(1)
    keys, _ = keys_for(list(960 + rng.normal(0, 20, 80)))
    assert speeds(keys) == []


def test_a_nod_to_the_side_is_ignored_but_leaving_is_followed_once():
    keys, _ = keys_for([900.0] * 30 + [1000.0] * 1 + [900.0] * 30)
    assert speeds(keys) == []
    keys, _ = keys_for([900.0] * 40 + [1050.0] * 40)
    moving = [k[0] for a, k in zip(keys, keys[1:]) if abs(k[1] - a[1]) > 1]
    assert MOVE_S[0] - 0.2 < max(moving) - min(moving) < MOVE_S[1]
    assert at(keys, 1) == pytest.approx(900 - CROP / 2) and at(keys, 19) == pytest.approx(1050 - CROP / 2)


def test_a_long_way_is_a_cut():
    keys, _ = keys_for([500.0] * 40 + [1400.0] * 40)
    (length, jump), = speeds(keys)
    assert length <= 0.0011 and jump > CUT_SHARE * CROP


def test_a_walking_subject_is_followed_smoothly_and_stays_in_the_crop():
    centers = list(np.linspace(400, 1500, 60))
    keys, times = keys_for(centers)
    for c, t in zip(centers, times):
        assert at(keys, t) <= c - 75 + 2 and c + 75 - 2 <= at(keys, t) + CROP
    assert max(j / d for d, j in speeds(keys)) < 200  # px/s: a glide, no jumps


@pytest.mark.parametrize("seed", range(6))
def test_the_subject_never_leaves_the_crop_for_long_and_keys_are_ordered(seed):
    rng = np.random.default_rng(seed)
    centers = np.clip(960 + np.cumsum(rng.normal(0, 35, 120)), 100, 1820).tolist()
    for i in rng.integers(0, 120, 15):
        centers[i] = None
    keys, times = keys_for(centers, cuts=[7.3, 7.35, 20.0])
    t = [k[0] for k in keys]
    assert all(b > a for a, b in zip(t, t[1:])) and t[0] == 0.0 and t[-1] == pytest.approx(30.0)
    assert all(0 <= v <= FRAME - CROP for _, v in keys)
    seen = [(c, x) for c, x in zip(centers, times) if c is not None]
    inside = [at(keys, x) - 2 <= c - 75 or c < 75 for c, x in seen]
    inside = [ok and (c + 75 <= at(keys, x) + CROP + 2 or c > FRAME - 75) for ok, (c, x) in zip(inside, seen)]
    assert np.mean(inside) > 0.97


def test_each_shot_is_framed_on_its_own_and_follow_mode(monkeypatch):
    centers = [600.0] * 20 + [1300.0] * 20
    keys, _ = keys_for(centers, cuts=[5.0])
    assert at(keys, 4.99) == pytest.approx(600 - CROP / 2) and at(keys, 5.0) == pytest.approx(1300 - CROP / 2)
    monkeypatch.setenv("CLIPMAKER_CAMERA", "follow")
    slow, _ = keys_for([900.0] * 40 + [1050.0] * 40)
    monkeypatch.delenv("CLIPMAKER_CAMERA")
    quick, _ = keys_for([900.0] * 40 + [1050.0] * 40)
    assert slow != quick


def test_no_subject_stays_in_the_centre():
    keys, _ = keys_for([None] * 20)
    assert {round(v) for _, v in keys} == {(FRAME - CROP) // 2}
