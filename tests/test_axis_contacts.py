import numpy as np
import pytest

from synthetic import ball_valve_points, random_pose
from vrp.axis import (AxisParams, compare_with_reference, estimate_ball_valve_axis, fit_circle_2d,
                      fit_plane_ransac)
from vrp.config import PipelineError
from vrp.contacts import ContactParams, lever_candidates


def tf(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def test_plane_and_circle_fits():
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-1, 1, (500, 2)), rng.normal(scale=0.001, size=500)]
    P[:50, 2] += rng.uniform(0.1, 0.5, 50)           # outliers
    n, c, inl, rms = fit_plane_ransac(P, 0.005)
    assert abs(abs(n[2]) - 1) < 1e-3 and not inl[:50].any() and rms < 0.0015
    t = rng.uniform(0, np.pi, 300)                    # half circle only
    xy = np.c_[0.3 + 0.022 * np.cos(t), -0.1 + 0.022 * np.sin(t)] + rng.normal(scale=2e-4, size=(300, 2))
    cc, r, _, _ = fit_circle_2d(xy)
    assert np.allclose(cc, [0.3, -0.1], atol=5e-4) and r == pytest.approx(0.022, abs=5e-4)


@pytest.mark.parametrize("phi", [90.0, 45.0, 10.0])
def test_ball_valve_axis_recovered(phi):
    rng = np.random.default_rng(int(phi))
    body, lever = ball_valve_points(rng, phi_deg=phi)
    T = random_pose(rng)
    est = estimate_ball_valve_axis(tf(T, body), tf(T, lever), AxisParams())
    err = compare_with_reference(est, T, phi)
    assert est["status"] == "ok", est["reasons"]
    assert err["stem_direction_error_deg"] < 1.0
    assert err["flow_axis_error_deg"] < 2.0
    assert err["reference_origin_to_estimated_stem_line_m"] < 0.003
    assert err["origin_error_m"] < 0.004
    assert est["lever_length_from_pivot_m"] == pytest.approx(0.100, abs=0.004)
    assert est["body_radius_m"] == pytest.approx(0.022, abs=0.001)
    assert err["lever_to_flow_axis_angle_error_deg"] < 2.0


def test_partial_body_is_flagged_weak():
    rng = np.random.default_rng(3)
    body, lever = ball_valve_points(rng, body_arc_deg=50)
    est = estimate_ball_valve_axis(body, lever, AxisParams())
    assert est["status"] == "weak" and any("circumference" in r for r in est["reasons"]), est["residuals"]


def test_too_few_points_is_an_error():
    with pytest.raises(PipelineError):
        estimate_ball_valve_axis(np.zeros((5, 3)), np.zeros((5, 3)), AxisParams())


def test_lever_candidates_geometry():
    rng = np.random.default_rng(4)
    body, lever = ball_valve_points(rng, phi_deg=90)
    est = estimate_ball_valve_axis(body, lever, AxisParams())
    xyz = np.vstack([body, lever])
    labels = np.r_[np.ones(len(body), int), np.full(len(lever), 2)]
    agreement = np.full(len(xyz), 0.9, np.float32)
    cands = lever_candidates(xyz, labels, agreement, est, ContactParams())
    kept = [c for c in cands if c.get("rank")]
    assert len(kept) >= 6
    for c in kept:
        p = np.array(c["position"])
        # In the valve frame the lever is along +y at phi = 90: arm = |y|, turning direction = -x
        assert c["lever_arm_m"] == pytest.approx(abs(p[1]), abs=0.003)
        assert np.dot(c["turn_direction_positive"], [-1, 0, 0]) > 0.99
        assert c["K_kinematic"] is None and "K unchecked" in c["score_basis"]
        assert c["collision_check"].startswith("unchecked")
    best = min(kept, key=lambda c: c["rank"])
    assert best["lever_arm_m"] > 0.05                # far from the hub ranks higher, all else equal


def test_unobserved_lever_section_is_rejected():
    rng = np.random.default_rng(5)
    body, lever = ball_valve_points(rng, phi_deg=90)
    est = estimate_ball_valve_axis(body, lever, AxisParams())
    gap = (lever[:, 1] > 0.05) & (lever[:, 1] < 0.07)   # a hole in the observed lever
    lever2 = lever[~gap]
    xyz = np.vstack([body, lever2])
    labels = np.r_[np.ones(len(body), int), np.full(len(lever2), 2)]
    cands = lever_candidates(xyz, labels, np.ones(len(xyz), np.float32), est, ContactParams(n_positions=10))
    assert any("insufficient observed surface" in r for c in cands for r in c["reject"])


def test_partly_observed_lever_keeps_the_stem_on_the_body_centre():
    """S03 case: only the outer ~half of the lever (printed grip) is reconstructed."""
    rng = np.random.default_rng(7)
    body, lever = ball_valve_points(rng, phi_deg=90)
    outer = lever[lever[:, 1] > 0.050]                # valve frame: lever along +y, keep 50-100 mm
    T = random_pose(rng)
    p = AxisParams(expected_lever_length_m=0.100)
    est = estimate_ball_valve_axis(tf(T, body), tf(T, outer), p)
    err = compare_with_reference(est, T, 90.0)
    assert err["reference_origin_to_estimated_stem_line_m"] < 0.003
    assert err["origin_error_m"] < 0.004
    assert est["stem_line_disagreement_m"] > 0.030     # the lever-tail rule would be ~50 mm off
    assert any("partly observed" in n for n in est["notes"])
    lo, hi = est["lever_observed_span_m"]
    assert lo == pytest.approx(0.050, abs=0.004) and hi == pytest.approx(0.100, abs=0.004)
    est_l = estimate_ball_valve_axis(tf(T, body), tf(T, outer), AxisParams(origin_method="lever_pivot"))
    assert est_l["status"] == "weak"                  # flagged, not trusted
    xyz = tf(T, np.vstack([body, outer]))
    labels = np.r_[np.ones(len(body), int), np.full(len(outer), 2)]
    cands = lever_candidates(xyz, labels, np.ones(len(xyz), np.float32), est, ContactParams())
    kept = [c for c in cands if c.get("rank")]
    assert kept and all(c["lever_arm_m"] > 0.048 for c in kept)   # only on the observed part
