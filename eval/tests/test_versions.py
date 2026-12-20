"""Input preparation versions: meta_setup.py records undistortion_version, summaries never mix versions,
weights are hashed in chunks."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd

from eval.run_format import sha256_file
from eval.runs import aggregate
from eval.runs.io import one_version, undistortion_version

REPO = Path(__file__).resolve().parents[2]


def _meta_setup():
    spec = importlib.util.spec_from_file_location("meta_setup", REPO / "jobs" / "scripts" / "meta_setup.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_meta_setup_reads_the_prepared_version(tmp_path):
    ms = _meta_setup()
    (tmp_path / "meta.yaml").write_text("n_frames: 3\nundistortion_version: 2\nfps: 20.0\n")
    assert ms.undistortion_version(tmp_path) == 2
    (tmp_path / "meta.yaml").write_text("n_frames: 3\n")              # prepared before versioning
    assert ms.undistortion_version(tmp_path) == 1


def _run(root, system, run, version):
    d = root / system / "ds" / "seq" / f"run_{run}"
    (d / "out").mkdir(parents=True)
    (d / "eval").mkdir()
    meta = {"program": "x"} | ({"undistortion_version": version} if version is not None else {})
    (d / "out" / "meta.json").write_text(json.dumps(meta))
    (d / "eval" / "metrics.json").write_text(json.dumps(
        {"system": system, "dataset": "ds", "sequence": "seq", "run": run, "ok": True,
         "ate": {"final": {"largest_map": {"rmse": 0.1 * run}}}}))
    return d


def test_one_version_defaults_to_the_newest(tmp_path):
    runs = [_run(tmp_path, "dpvo", 1, None), _run(tmp_path, "dpvo", 2, 2), _run(tmp_path, "dpvo", 3, 2)]
    assert [undistortion_version(r) for r in runs] == [1, 2, 2]
    sel, v = one_version(runs)
    assert v == 2 and sel == runs[1:]
    sel, v = one_version(runs, 1)
    assert v == 1 and sel == runs[:1]


def test_aggregate_never_mixes_versions(tmp_path):
    for r, v in ((1, None), (2, None), (3, 2), (4, 2)):
        _run(tmp_path, "dpvo", r, v)
    root = tmp_path / "dpvo"
    aggregate.main(["--results-root", str(root), "--no-status-plots"])
    R = pd.read_csv(root / "summary_runs.csv")
    assert sorted(R["run"]) == [3, 4] and set(R["undistortion_version"]) == {2}
    S = pd.read_csv(root / "summary.csv")
    assert S["undistortion_version"].tolist() == [2] and S["n_runs"].tolist() == [2]
    assert "undistortion version 2" in (root / "summary.md").read_text()
    aggregate.main(["--results-root", str(root), "--no-status-plots", "--undistortion-version", "1"])
    R = pd.read_csv(root / "summary_runs.csv")
    assert sorted(R["run"]) == [1, 2] and set(R["undistortion_version"]) == {1}


def test_aggregate_counts_runs_without_metrics_as_failed(tmp_path):
    _run(tmp_path, "dpvo", 1, 2)
    crashed = tmp_path / "dpvo" / "ds" / "seq" / "run_2" / "out"          # crashed before meta.json / eval
    crashed.mkdir(parents=True)
    (crashed / "status.txt").write_text("status=failed\nexit_code=134\nsystem=dpvo\ndataset=ds\nsequence=seq\n"
                                        "runtime_s=101\nundistortion_version=2\n")
    root = tmp_path / "dpvo"
    aggregate.main(["--results-root", str(root), "--no-status-plots"])
    R = pd.read_csv(root / "summary_runs.csv").sort_values("run")
    assert R["run"].tolist() == [1, 2] and R["ok"].tolist() == [True, False] and R["runtime_s"].iloc[1] == 101
    S = pd.read_csv(root / "summary.csv")
    assert S["successful"].tolist() == ["1/2"] and S["n_runs"].tolist() == [2]
    assert S["ate_final_rmse"].tolist() == [0.1]                          # accuracy over successful runs only


def test_sha256_file_reads_in_chunks(tmp_path):
    blob = bytes(range(256)) * 9000 + b"tail"                         # > two 1 MiB chunks
    (tmp_path / "w.pth").write_bytes(blob)
    assert sha256_file(tmp_path / "w.pth", chunk=1 << 20) == hashlib.sha256(blob).hexdigest()
    assert sha256_file(tmp_path / "w.pth", chunk=7) == hashlib.sha256(blob).hexdigest()
