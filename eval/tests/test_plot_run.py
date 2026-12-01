import numpy as np

from eval.plot_run import compute, plot_all


def test_full_ground_truth_is_kept_where_the_estimate_has_no_pose(tmp_path):
    n = 100
    t = 1000.0 + 0.05 * np.arange(n)
    xyz = np.column_stack([np.cos(0.05 * np.arange(n)), np.sin(0.07 * np.arange(n)), 0.01 * np.arange(n)])

    def write(name, ids, scale=1.0):
        (tmp_path / name).write_text("".join(
            f"{t[i]:.9f} {' '.join(f'{v:.9f}' for v in scale * xyz[i])} 0 0 0 1\n" for i in ids))

    write("gt.txt", range(n))
    write("est.txt", [i for i in range(10, n) if not 40 <= i < 60], scale=0.5)   # late start and a gap
    (tmp_path / "rgb.txt").write_text("".join(f"{v:.9f} rgb/x.png\n" for v in t))

    d = compute(tmp_path / "est.txt", tmp_path / "gt.txt", tmp_path / "rgb.txt")
    assert len(d["gt_xyz"]) == n                                  # not reduced to the estimate
    np.testing.assert_allclose(d["gt_image"], np.arange(n), atol=1e-6)
    assert np.isnan(d["ate"][40:60]).all() and np.isnan(d["ate"][:10]).all()
    assert np.nanmax(d["ate"]) < 1e-6 and np.isfinite(d["ate"]).sum() == 70

    plot_all(d, tmp_path, "test")
    assert (tmp_path / "trajectory.png").exists()
