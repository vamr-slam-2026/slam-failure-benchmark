"""Shared run format: writer -> output check -> format check -> post-processing, for strided runs
of DPVO- and MASt3R-like systems against the synthetic ORB-SLAM3 run (template)."""
import json

import numpy as np
import pandas as pd
import pytest

from eval import check_format
from eval.run_format import (FRAME_COLUMNS, SYSTEM_EXTRA_COLUMNS, RunWriter, read_frame_list, state_events)
from eval.runs import check_outputs, postprocess
from eval.runs.io import load_run
from eval.tests import orb_synthetic as syn
from eval.tests.synthetic import corrupt, make_gt


def write_status(d, system):
    keys = ["status", "exit_code", "system", "dataset", "sequence", "runtime_s", "start", "host", "slurm_job_id",
            "system_commit", "bench_commit", "n_poses", "n_frames"]
    (d / "status.txt").write_text("".join(f"{k}={system if k == 'system' else 'x'}\n" for k in keys))


def orb_reference(tmp_path):
    prepared = syn.write_prepared(tmp_path)
    ref = syn.write_run(tmp_path)
    meta = json.loads((ref / "meta.json").read_text())
    from eval.run_format import META_KEYS, META_RUN_KEYS
    full = {k: meta.get(k) for k in META_KEYS + META_RUN_KEYS}
    full["program"] = "mono_tum (vamr)"
    (ref / "meta.json").write_text(json.dumps(full))
    write_status(ref, "orbslam3")
    return ref, prepared


def write_strided_run(tmp_path, prepared, system: str, stride: int = 2, lost=(150, 160), init=8):
    """A run in the shared format as dpvo_run.py / mast3r_run.py write it."""
    frames = read_frame_list(prepared)
    gt = make_gt(len(frames), syn.RATE)
    est = corrupt(gt, jump_frame=None, scale_start=1.0, scale_end=1.0, sim3_scale=1.5, seed=3)
    xyz, q = syn._split(est)
    out = tmp_path / "results" / system / "synth" / "seq" / "run_1"
    W = RunWriter(out, frames, system, SYSTEM_EXTRA_COLUMNS[system])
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
        if valid or is_kf:
            final[fidx] = pose
        if is_kf:
            kf[fidx] = pose
    W.row(400)["events"].append("loop_closure:100-400")
    W.add_state_events()
    W.write_frames()
    W.write_trajectories(final, kf)
    for f in ("loop_closures.csv", "T_CkCf.csv")[: 1 if system == "dpvo" else 2]:
        (out / f).write_text("frame_idx_old,frame_idx_new,added_at_frame_idx\n100,400,400\n")
    tot = W.frame_totals()
    W.write_meta(dict(program=f"{system}_run.py (vamr)", n_maps_created=1, n_maps_final=1, n_loop_closures=1,
                      n_map_merges=0, n_resets=0, **tot),
                 {"system": system, ("stride" if system == "dpvo" else "subsample"): stride,
                  "n_images_sequence": len(frames)})
    m = json.loads((out / "meta.json").read_text())
    spec = m.pop("system_specific")
    m.update(dataset="synth", sequence="seq", system_commit="x", bench_commit="x", slurm_job_id="", run_id="1",
             settings_sha256=None, system_specific=spec)
    (out / "meta.json").write_text(json.dumps(m))
    write_status(out, system)
    return out


@pytest.mark.parametrize("system", ["dpvo", "mast3r"])
def test_strided_run_passes_checks_and_postprocess(tmp_path, system):
    ref, prepared = orb_reference(tmp_path)
    run = write_strided_run(tmp_path, prepared, system)

    cols = pd.read_csv(run / "poses_per_image.csv", nrows=0).columns.tolist()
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
    p = run / "poses_per_image.csv"
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    df = df[[c for c in df.columns if c not in ("n_inliers",)] + ["n_inliers"]]   # moved column
    df.to_csv(p, index=False)
    (run / "traj_online.txt").unlink()
    m = json.loads((run / "meta.json").read_text())
    m["init_frame_idx"] = 0                                  # system key outside system_specific
    (run / "meta.json").write_text(json.dumps(m))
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
