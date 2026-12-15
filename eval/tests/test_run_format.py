"""Shared run format: writer -> output check -> format check -> post-processing, for strided runs
of DPVO- and MASt3R-like systems against the synthetic ORB-SLAM3 run (template)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval import check_format
from eval.run_format import (FRAME_COLUMNS, SYSTEM_EXTRA_COLUMNS, SYSTEM_EXTRA_FILES, RunWriter, read_frame_list,
                             state_events)
from eval.runs import check_outputs, postprocess
from eval.runs.io import load_run
from eval.tests import orb_synthetic as syn
from eval.tests.synthetic import corrupt, make_gt


def write_status(d, system):
    keys = ["status", "exit_code", "system", "dataset", "sequence", "runtime_s", "start", "host", "slurm_job_id",
            "system_commit", "bench_commit", "n_poses", "n_frames"]
    (d / "out" / "status.txt").write_text("".join(f"{k}={system if k == 'system' else 'x'}\n" for k in keys))


def orb_reference(tmp_path):
    prepared = syn.write_prepared(tmp_path)
    ref = syn.write_run(tmp_path)
    meta = json.loads((ref / "out" / "meta.json").read_text())
    from eval.run_format import META_KEYS, META_RUN_KEYS
    full = {k: meta.get(k) for k in META_KEYS + META_RUN_KEYS}
    full["program"] = "mono_tum (vamr)"
    (ref / "out" / "meta.json").write_text(json.dumps(full))
    write_status(ref, "orbslam3")
    return ref, prepared


def write_strided_run(tmp_path, prepared, system: str, stride: int = 2, lost=(150, 160), init=8):
    """A run in the shared format as dpvo_run.py / mast3r_run.py write it."""
    frames = read_frame_list(prepared)
    gt = make_gt(len(frames), syn.RATE)
    est = corrupt(gt, jump_frame=None, scale_start=1.0, scale_end=1.0, sim3_scale=1.5, seed=3)
    xyz, q = syn._split(est)
    out = tmp_path / "results" / system / "synth" / "seq" / "run_1"
    W = RunWriter(out / "out", frames, system, SYSTEM_EXTRA_COLUMNS[system])
    final, kf = {}, {}
    for k, fidx in enumerate(range(0, len(frames), stride)):
        pose = np.r_[xyz[fidx], q[fidx]]
        if k < init:
            state, valid = "NOT_INITIALIZED", False
        elif lost[0] <= fidx < lost[1]:
            state = "RECENTLY_LOST" if fidx == lost[0] else "LOST"
            valid = False
        else:
            state, valid = "OK", True
        is_kf = (k % 5 == 0) and (state != "LOST" and state != "RECENTLY_LOST")
        extra = {c: None for c in SYSTEM_EXTRA_COLUMNS[system]}
        if system == "mast3r":
            extra.update(raw_mode="TRACKING" if state != "LOST" else "RELOC", try_reloc=fidx == lost[0],
                         match_frac=0.4)
        else:
            extra.update(conf_mean=0.7, n_edges=100)
        events = ["global_ba"] if system == "dpvo" and k == 50 else []
        if system == "mast3r" and state == "LOST":
            events = ["reloc_attempt", "reloc_failed"]
        W.add_frame(fidx, state, valid, pose if valid else None, is_keyframe=is_kf, track_time_ms=20.0,
                    events=events, extra=extra)
        end_pose = pose + np.r_[1e-3, 0, 0, 0, 0, 0, 0]     # end-of-run pose differs from the online one
        if valid or is_kf:
            final[fidx] = end_pose
        if is_kf:
            kf[fidx] = end_pose
    W.row(400)["events"].append("loop_closure:100-400")
    W.add_state_events()
    W.write_frames()
    W.write_trajectories(final, kf)
    for f in SYSTEM_EXTRA_FILES[system]:
        if f == "gauge_log.csv":        # no normalize() call: online poses already in the final gauge
            from eval.run_format import GAUGE_LOG_COLUMNS
            (out / "out" / f).write_text(",".join(GAUGE_LOG_COLUMNS) + "\n")
        else:
            (out / "out" / f).write_text("frame_idx_old,frame_idx_new,added_at_frame_idx\n100,400,400\n")
    tot = W.frame_totals()
    W.write_meta(dict(program=f"{system}_run.py (vamr)", n_maps_created=1, n_maps_final=1, n_loop_closures=1,
                      n_map_merges=0, n_resets=0, **tot),
                 {"system": system, ("stride" if system == "dpvo" else "subsample"): stride,
                  "n_images_sequence": len(frames)})
    m = json.loads((out / "out" / "meta.json").read_text())
    spec = m.pop("system_specific")
    m.update(dataset="synth", sequence="seq", system_commit="x", bench_commit="x", slurm_job_id="", run_id="1",
             settings_sha256=None, system_specific=spec)
    (out / "out" / "meta.json").write_text(json.dumps(m))
    write_status(out, system)
    return out


@pytest.mark.parametrize("system", ["dpvo", "mast3r"])
def test_strided_run_passes_checks_and_postprocess(tmp_path, system):
    ref, prepared = orb_reference(tmp_path)
    run = write_strided_run(tmp_path, prepared, system)

    cols = pd.read_csv(run / "out" / "poses_per_image.csv", nrows=0).columns.tolist()
    assert cols == FRAME_COLUMNS + SYSTEM_EXTRA_COLUMNS[system]
    assert check_outputs.check(run, prepared) == []
    assert check_format.compare(ref, run) == []

    m = postprocess.postprocess(run, prepared, make_plots=False)
    T = pd.read_csv(run / "eval" / "frames_eval.csv")
    assert len(T) == syn.N                                   # one row per image of the sequence
    assert T["processed"].sum() == len(range(0, syn.N, 2))
    assert (T.loc[T["processed"] == 0, "pose_valid"] == 0).all()
    assert m["system"] == system
    assert m["coverage"]["processed"] == pytest.approx(0.5)
    assert m["counts"]["loop_closure"] == 1
    assert m["ate"]["final"]["largest_map"]["aligned"]
    if system == "mast3r":
        assert m["counts"]["reloc_failed"] == 4 and m["counts"]["tracking_lost"] == 1
        assert m["counts"]["relocalized"] == 1


def test_format_check_reports_differences(tmp_path):
    ref, prepared = orb_reference(tmp_path)
    run = write_strided_run(tmp_path, prepared, "dpvo")
    p = run / "out" / "poses_per_image.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    df = df[[c for c in df.columns if c not in ("n_inliers",)] + ["n_inliers"]]   # moved column
    df.to_csv(p, index=False)
    (run / "out" / "traj_online.txt").unlink()
    m = json.loads((run / "out" / "meta.json").read_text())
    m["init_frame_idx"] = 0                                  # system key outside system_specific
    (run / "out" / "meta.json").write_text(json.dumps(m))
    d = "\n".join(check_format.compare(ref, run))
    assert "column 16" in d and "missing file traj_online.txt" in d and "init_frame_idx" in d


def test_load_run_needs_frame_list_for_strided_runs(tmp_path):
    _, prepared = orb_reference(tmp_path)
    run = write_strided_run(tmp_path, prepared, "dpvo")
    with pytest.raises(ValueError, match="frame list"):
        load_run(run)
    r = load_run(run, read_frame_list(prepared))
    assert len(r.frames) == syn.N and r.system == "dpvo"
    assert (r.final.idx >= 0).all() and (r.final.idx % 2 == 0).all()


def test_state_events_follow_orbslam3_rules():
    ev = state_events(["NOT_INITIALIZED", "OK", "RECENTLY_LOST", "LOST", "OK"], [0] * 5)
    assert ev == [[], ["init_done"], ["recently_lost"], ["tracking_lost"], ["relocalized"]]


def test_writer_refuses_unknown_states_extras_and_meta_keys(tmp_path):
    _, prepared = orb_reference(tmp_path)
    W = RunWriter(tmp_path / "r", read_frame_list(prepared), "dpvo", SYSTEM_EXTRA_COLUMNS["dpvo"])
    with pytest.raises(ValueError):
        W.add_frame(0, "TRACKING", False)
    with pytest.raises(ValueError):
        W.add_frame(0, "OK", False, extra={"not_declared": 1})
    with pytest.raises(ValueError):
        W.write_meta({"stride": 2}, {})


def test_strided_gaps_ignore_skipped_images(tmp_path):
    _, prepared = orb_reference(tmp_path)
    run = write_strided_run(tmp_path, prepared, "dpvo", lost=(10**6, 10**6))      # never lost
    m = postprocess.postprocess(run, prepared, make_plots=False)
    T = pd.read_csv(run / "eval" / "frames_eval.csv")
    after_init = (T["processed"] == 1) & (T["frame_idx"] >= 18)    # past init (frame 16 follows a real gap)
    assert T.loc[after_init, "rpe_spans_gap"].sum() == 0          # skipped images are not gaps
    info = m["run_info"]
    assert info["system"] == "dpvo" and info["stride"] == 2 and info["n_processed"] == len(range(0, syn.N, 2))
    assert isinstance(m["run"], int) and m["evaluated"]["filtering"] == "none"


def test_droid_adapter_runs_through_the_same_evaluation(tmp_path):
    from eval.runs.adapt_droid import adapt
    ref, prepared = orb_reference(tmp_path)
    frames = read_frame_list(prepared)
    gt = make_gt(len(frames), syn.RATE)
    est = corrupt(gt, jump_frame=None, scale_start=1.0, scale_end=1.0, sim3_scale=1.3, seed=5)
    xyz, q = syn._split(est)
    d = tmp_path / "results" / "droid" / "synth" / "seq" / "run_1"
    (d / "out").mkdir(parents=True)
    (d / "out" / "traj.txt").write_text("".join(f"{float(frames[i][0]):.9f} " + " ".join(f"{v:.9f}" for v in (*xyz[i], *q[i]))
                                        + "\n" for i in range(0, len(frames), 2)))
    write_status(d, "droid")
    assert adapt(d, prepared)["stride"] == 2
    assert check_outputs.check(d, prepared) == []
    assert check_format.compare(ref, d) == []
    m = postprocess.postprocess(d, prepared, make_plots=False)
    assert m["system"] == "droid" and m["run_info"]["instrumented"] is False
    assert m["ate"]["final"]["largest_map"]["aligned"] and m["coverage"]["online_valid"] == 0


def test_loop_closure_with_copied_online_poses_is_reported(tmp_path):
    _, prepared = orb_reference(tmp_path)
    run = write_strided_run(tmp_path, prepared, "dpvo")
    f = pd.read_csv(run / "out" / "poses_per_image.csv", dtype=str, keep_default_na=False)
    v = f["pose_valid"] == "1"
    lines = [f"{float(r.timestamp):.9f} {r.tx} {r.ty} {r.tz} {r.qx} {r.qy} {r.qz} {r.qw}\n" for r in f[v].itertuples()]
    (run / "out" / "traj_final.txt").write_text("".join(lines))                 # final = online: copied
    (run / "out" / "traj_final_maps.csv").write_text("timestamp,map_id\n" + "".join(f"{float(t):.9f},0\n" for t in f[v]["timestamp"]))
    assert any("loop closure" in e for e in check_outputs.check(run, prepared))


def test_meta_setup_orbslam3_reads_settings(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("meta_setup", Path(__file__).resolve().parents[2] / "jobs" / "scripts" / "meta_setup.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    ref, prepared = orb_reference(tmp_path)
    (prepared / "orbslam3.yaml").write_text("%YAML:1.0\nCamera1.fx: 458.0\nCamera1.fy: 457.0\nCamera1.cx: 367.0\n"
                                           "Camera1.cy: 248.0\nCamera.width: 752\nCamera.height: 480\n"
                                           "ORBextractor.nFeatures: 1500\nORBextractor.scaleFactor: 1.2\n")
    (ref / "out" / "meta.json").write_text(json.dumps({"program": "mono_tum (vamr)", "settings": str(prepared / "orbslam3.yaml")}))
    ms.main([str(ref / "out" / "meta.json"), "orbslam3", "synth", "seq", "c", "b", "", "1", str(prepared)])
    m = json.loads((ref / "out" / "meta.json").read_text())
    assert m["input_width"] == 752 and m["input_fx"] == 458.0 and m["calibrated"] is True
    assert m["system_specific"]["ORBextractor"]["nFeatures"] == 1500 and m["frames_sha256"]
    assert list(m)[-1] == "system_specific" and m["settings_sha256"] == m["calib_sha256"]


def test_migrate_run_layout_moves_raw_files_only(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "migrate", Path(__file__).resolve().parents[2] / "scripts" / "migrate_run_layout.py")
    mig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig)
    run = tmp_path / "results" / "orbslam3" / "synth" / "seq" / "run_1"
    (run / "eval").mkdir(parents=True)
    for f in ("status.txt", "poses_per_image.csv", "traj_final.txt", "meta.json", "results.json", "timeline.png"):
        (run / f).write_text("x\n")
    (run / "eval" / "metrics.json").write_text("{}")
    from eval.run_format import raw_dir
    with pytest.raises(FileNotFoundError):
        raw_dir(run)                                     # old layout is refused
    mig.main([str(tmp_path / "results")])
    assert sorted(p.name for p in (run / "out").iterdir()) == ["meta.json", "poses_per_image.csv", "status.txt",
                                                               "traj_final.txt"]
    assert (run / "results.json").exists() and (run / "timeline.png").exists() and (run / "eval" / "metrics.json").exists()
    assert raw_dir(run) == run / "out"
    mig.main([str(tmp_path / "results")])               # idempotent
    assert len(list((run / "out").iterdir())) == 4
