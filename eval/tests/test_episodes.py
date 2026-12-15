"""eval.episodes.extract_episodes on synthetic state sequences (20 Hz)."""
import numpy as np
import pandas as pd

from eval.episodes import extract_episodes as X

FPS = 20.0


def frames(states: str, maps=None):
    """One char per frame: I NOT_INITIALIZED, O OK, R RECENTLY_LOST, L LOST."""
    name = {"I": "NOT_INITIALIZED", "O": "OK", "R": "RECENTLY_LOST", "L": "LOST"}
    st = [name[c] for c in states]
    n = len(st)
    return pd.DataFrame({"frame_idx": np.arange(n), "state": st,
                         "pose_valid": [s == "OK" for s in st],
                         "map_id": np.zeros(n, int) if maps is None else np.asarray(maps)}), np.arange(n) / FPS


def eps_of(states, maps=None, final=None, run=1):
    f, t = frames(states, maps)
    fm = np.full(len(f), -1) if final is None else np.asarray(final)
    return X.run_episodes(f, run, t, fm), t


def seq(*parts):
    return "".join(c * k for c, k in parts)


def test_init_excluded_and_simple_gap():
    eps, _ = eps_of(seq(("I", 30), ("O", 100), ("R", 40), ("O", 100)))
    assert len(eps) == 1
    e = eps[0]
    assert (e.start, e.end, e.last_valid, e.recovered, e.outcome) == (130, 170, 129, True, "relocalized")
    assert abs(e.duration - 2.0) < 1e-9 and not X.is_blip(e)


def test_short_ok_phase_merges_gaps():
    # 1.5 s OK between two gaps: one episode; 2.5 s: two
    e1, _ = eps_of(seq(("O", 100), ("R", 20), ("O", 30), ("R", 20), ("O", 100)))
    e2, _ = eps_of(seq(("O", 100), ("R", 20), ("O", 50), ("R", 20), ("O", 100)))
    assert len(e1) == 1 and e1[0].merged and e1[0].n_gaps == 2 and abs(e1[0].no_pose - 2.0) < 1e-9
    assert abs(e1[0].duration - 3.5) < 1e-9
    assert len(e2) == 2 and not e2[0].merged


def test_blip_and_unrecovered_never_blip():
    eps, _ = eps_of(seq(("O", 100), ("R", 5), ("O", 100), ("R", 5)))
    assert [X.is_blip(e) for e in eps] == [True, False]
    assert eps[1].outcome == "not recovered"


def test_outcomes_new_map_and_merged_later():
    st = seq(("O", 100), ("L", 20), ("I", 10), ("O", 100))
    maps = [0] * 100 + [1] * 130
    e_new, _ = eps_of(st, maps, final=[0] * 100 + [-1] * 30 + [1] * 100)
    e_mrg, _ = eps_of(st, maps, final=[0] * 100 + [-1] * 30 + [0] * 100)
    assert e_new[0].outcome == "new map" and e_mrg[0].outcome == "new map, merged later"


def test_clip_window_normal_and_capped():
    eps, t = eps_of(seq(("O", 100), ("R", 40), ("O", 100)))
    f0, f1, trunc = X.clip_window(eps[0], t)
    assert (f0, f1, trunc) == (99 - 40, 140 + 20, False)          # 2 s before last valid, 1 s after recovery
    eps, t = eps_of(seq(("O", 30), ("R", 300), ("O", 100)))      # 15 s gap
    f0, f1, trunc = X.clip_window(eps[0], t)
    assert f0 == 0 and trunc and abs(t[f1] - (eps[0].t_start + 8.0)) < 1e-9
    eps, t = eps_of(seq(("O", 100), ("L", 400)))                 # never recovers
    f0, f1, trunc = X.clip_window(eps[0], t)
    assert trunc and abs(t[f1] - (eps[0].t_start + 8.0)) < 1e-9
    eps, t = eps_of(seq(("O", 100), ("L", 60)))                  # sequence ends before the cap
    assert X.clip_window(eps[0], t)[1:] == (159, False)


def test_grouping_one_row_per_episode_and_representative():
    E = X.Episode
    mk = lambda run, a, b: E(run, int(a * FPS), int(b * FPS), a, b, b - a, b - a, 1, True, "relocalized", 0)
    eps = [mk(1, 10.0, 12.0), mk(2, 10.4, 12.5), mk(3, 10.9, 11.0), mk(4, 30.0, 31.0), mk(2, 30.5, 34.0),
           mk(1, 11.5, 12.0)]   # run 1 twice near 10-12 s: must not join the same group twice
    G = X.group_episodes(eps)
    runs = [sorted(e.run for e in g) for g in G]
    assert runs == [[1, 2, 3], [1], [2, 4]]
    assert X.representative(G[0]).run == 2                       # start 10.4 = median start
    assert X.representative(G[2]).run == 2                       # tie 30.0 / 30.5 around 30.25 -> lowest run


def write_run(root, run, states):
    f, t = frames(states)
    d = root / "orbslam3" / "ds" / "seq" / f"run_{run}" / "out"
    d.mkdir(parents=True)
    f["image_file"] = [f"rgb/{i:06d}.png" for i in range(len(f))]
    f["timestamp"] = [f"{100 + x:.6f}" for x in t]
    f["pose_valid"] = f["pose_valid"].astype(int)
    f["is_keyframe"] = 0
    f["events"] = ""
    f["f2f_method"] = ""
    f.to_csv(d / "poses_per_image.csv", index=False)
    (d / "meta.json").write_text('{"undistortion_version": 2}')


def test_episodes_runs_has_group_id(tmp_path):
    write_run(tmp_path, 1, seq(("O", 100), ("R", 40), ("O", 100), ("R", 5), ("O", 100)))   # episode + blip
    write_run(tmp_path, 2, seq(("O", 102), ("R", 40), ("O", 203)))
    res = X.extract_sequence(tmp_path, "ds", "seq", allow_mismatch=True)
    X.write_sequence(res, tmp_path / "out")
    er = pd.read_csv(tmp_path / "out" / "episodes_runs.csv", keep_default_na=False)
    assert list(er.columns[:2]) == ["run", "episode"]
    assert er[["run", "start", "episode", "blip"]].values.tolist() == [[1, 100, "ep01", False], [1, 240, "", True],
                                                                       [2, 102, "ep01", False]]
    assert [r["episode"] for r in res["rows"]] == ["ep01"]
    assert er[["t_start", "duration"]].values.tolist()[0] == [5.0, 2.0]
    assert (er[["t_start", "t_end", "duration", "no_pose"]].map(lambda v: round(v, 3) == v)).all().all()


def test_read_keypoints(tmp_path):
    import struct
    from eval.episodes import keypoints as KP
    b = b"VKP1" + struct.pack("<i", 8)
    b += struct.pack("<ii", 0, -1)                                   # no record
    xs, ys = [10.125, 700.5], [3.0, 479.875]
    b += struct.pack("<ii", 1, 2) + struct.pack("<2H", *[round(v * 8) for v in xs]) \
        + struct.pack("<2H", *[round(v * 8) for v in ys]) + bytes([0, 3]) + bytes([KP.INLIER, KP.OUTLIER])
    b += struct.pack("<ii", 2, 0)                                    # record without keypoints
    p = tmp_path / "keypoints.bin"
    p.write_bytes(b)
    k = KP.read_keypoints(p)
    assert k[0] is None and len(k[2].x) == 0
    assert k[1].x.tolist() == xs and k[1].y.tolist() == ys and k[1].octave.tolist() == [0, 3]
    assert k[1].counts() == {"unmatched": 0, "inlier": 1, "outlier": 1, "temporary": 0, "init_match": 0}
    p.write_bytes(b[:-3])
    try:
        KP.read_keypoints(p)
        assert False
    except ValueError:
        pass
