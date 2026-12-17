"""Helpers and report of the end-to-end smoke test (jobs/checks/e2e_smoke.sh). Read only, except below --out /
the smoke root.

    python eval/checks/e2e_report.py setup    --src-raw R --dst-raw D --full tum/fr1_desk ... \
        --subset-datasets euroc bonn ... [--subset-seqs euroc/MH_01_easy ...] --n-subset 100 --out sequences.json
        D/<path> of a --full sequence: a link to R/<path>. Of a subset sequence: a mirror of R/<path> (links to every
        file and folder) whose frame list (the 'images' file of configs/sequences.yaml) holds the first N frames.
    python eval/checks/e2e_report.py snapshot --real-results DIR --src-prepared DIR --repo DIR --out F.json
        size + mtime of the real summaries, signals and prepared meta files (compared start vs end).
    python eval/checks/e2e_report.py report   --smoke-root S [--real-results DIR]
        -> S/report.md, S/report.json (matrix sequence x system x step, failures with log excerpts, runtimes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

SYSTEMS = ["orbslam3", "dpvo", "mast3r"]
GT_ASSOC_S = 0.02                      # TUM associate.py default max difference
EXPECTED_RUNS = {"A": {"orbslam3": [1, 2], "dpvo": [1], "mast3r": [1]}, "B": {"orbslam3": [1]}, "C": {}}
NEVER_INIT = "tum/fr3_nostructure_notexture_far"
MANY_EPISODES = "tum/fr1_floor"
# preparation version the smoke test expects (3: raw distorted images, every system undistorts itself)
PREP_VERSION = int(re.search(r"^UNDISTORTION_VERSION = (\d+)", (REPO / "scripts" / "convert" / "prepare_sequence.py")
                             .read_text(), re.M).group(1))


# =========================================================================== setup
def load_entries() -> list[dict]:
    return yaml.safe_load((REPO / "configs" / "sequences.yaml").read_text())["sequences"]


def entry_of(entries, sid):
    ds, seq = sid.split("/", 1)
    return next((e for e in entries if e["dataset"] == ds and e["sequence"] == seq), None)


def link(dst: Path, src: Path):
    if dst.is_symlink() or dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst)


def link_siblings(src_parent: Path, dst_parent: Path, skip: str):
    dst_parent.mkdir(parents=True, exist_ok=True)
    for c in src_parent.iterdir():
        if c.name != skip:
            link(dst_parent / c.name, c)


def truncate_list(src: Path, dst: Path, n: int) -> int:
    out, k = [], 0
    for line in src.read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            if k >= n:
                break
            k += 1
        out.append(line)
    dst.write_text("\n".join(out) + "\n")
    return k


def mirror(src_seq: Path, dst_seq: Path, images_rel: str, n: int) -> int:
    parts = Path(images_rel).parts
    cs, cd = src_seq, dst_seq
    for i, part in enumerate(parts):
        link_siblings(cs, cd, part)
        if i == len(parts) - 1:
            return truncate_list(cs / part, cd / part, n)
        cs, cd = cs / part, cd / part
    return 0


def cmd_setup(a):
    entries = load_entries()
    res = []
    for i, sid in enumerate(a.full):
        e = entry_of(entries, sid)
        grp = "A" if i == 0 else "B"
        if e is None:
            res.append(dict(id=sid, group=grp, status="SKIPPED", reason="not in configs/sequences.yaml"))
            continue
        src = a.src_raw / e["path"]
        if not src.is_dir():
            res.append(dict(id=sid, group=grp, status="SKIPPED", reason=f"raw sequence missing: {src}"))
            continue
        link_siblings(src.parent, a.dst_raw / Path(e["path"]).parent, skip=src.name)
        link(a.dst_raw / e["path"], src)
        res.append(dict(id=sid, group=grp, status="ok", raw=str(src), n_frames_expected=None))
    chosen = {s.split("/")[0]: s for s in (a.subset_seqs or [])}
    for ds in a.subset_datasets:
        cand = [entry_of(entries, chosen[ds])] if ds in chosen else [e for e in entries if e["dataset"] == ds]
        cand = [e for e in cand if e is not None]
        ok = [e for e in cand if (a.src_raw / e["path"] / ".downloaded").exists()] or \
             [e for e in cand if (a.src_raw / e["path"]).is_dir()]
        if not ok:
            checked = sorted({str(a.src_raw / Path(e["path"]).parent) for e in cand}) or [str(a.src_raw / ds)]
            res.append(dict(id=f"{ds}/-", group="C", status="SKIPPED",
                            reason=f"no raw sequence of {ds} on the cluster (checked {', '.join(checked)})"))
            continue
        e = ok[0]
        src, dst = a.src_raw / e["path"], a.dst_raw / e["path"]
        try:
            link_siblings(src.parent, dst.parent, skip=src.name)
            k = mirror(src, dst, e["images"], a.n_subset)
            res.append(dict(id=f"{ds}/{e['sequence']}", group="C", status="ok", raw=str(src), n_frames_expected=k))
        except Exception as ex:  # noqa: BLE001
            res.append(dict(id=f"{ds}/{e['sequence']}", group="C", status="SKIPPED",
                            reason=f"mirror of {src} failed: {type(ex).__name__}: {ex}"))
    a.out.write_text(json.dumps(res, indent=2))
    for r in res:
        print(f"[setup] {r['group']} {r['id']}: {r['status']} {r.get('reason', '')}")


# =========================================================================== snapshot
def cmd_snapshot(a):
    pats = [(a.real_results, ["*/summary*.csv", "*/summary.md", "orbslam3/episodes_orbslam3.*",
                              "orbslam3/comp_summary/*", "signals_v2/*/*", "*/*/*/statusRuns.png",
                              "*/*/*/run_*/out/status.txt", "*/*/*/run_*/eval/metrics.json"]),
            (a.src_prepared, ["*/*/meta.yaml", "*/*/sequence_signals.csv"]),
            (a.repo, ["signals/*/*.csv", "results/checks/*"])]
    snap = {}
    for root, globs in pats:
        if root is None or not root.is_dir():
            continue
        for g in globs:
            for f in root.glob(g):
                if f.is_file():
                    st = f.stat()
                    snap[str(f)] = [st.st_size, st.st_mtime_ns]
    a.out.write_text(json.dumps(snap))
    print(f"[snapshot] {len(snap)} files -> {a.out}")


# =========================================================================== report helpers
class Cell:
    def __init__(self):
        self.items = []             # (status, message, extra)

    def add(self, ok, msg, fix=None, log=None):
        st = {True: "PASS", False: "FAIL", None: "INFO"}.get(ok, ok)
        self.items.append(dict(status=st, msg=msg, fix=fix, log=str(log) if log else None))

    @property
    def status(self):
        s = [i["status"] for i in self.items]
        if "FAIL" in s:
            return "FAIL"
        if "PASS" in s:
            return "PASS"
        if "SKIPPED" in s:
            return "SKIPPED"
        if "N/A" in s:
            return "N/A"
        return "INFO" if s else "N/A"


def read_kv(p: Path) -> dict:
    if not p.exists():
        return {}
    return dict(l.split("=", 1) for l in p.read_text().splitlines() if "=" in l)


def find_key(d, key):
    """First value of key at any depth of a dict/list (None if absent)."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def png_ok(p: Path) -> tuple[bool, str]:
    import cv2
    if not p.exists():
        return False, f"missing {p}"
    if p.stat().st_size == 0:
        return False, f"empty {p}"
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        return False, f"does not decode: {p}"
    return True, f"{p.name} {img.shape[1]}x{img.shape[0]}"


def nonempty(p: Path) -> tuple[bool, str]:
    if not p.exists():
        return False, f"missing {p}"
    return p.stat().st_size > 0, f"{p.name} {p.stat().st_size} B"


def frames_of(prepared: Path) -> np.ndarray:
    ts = []
    for line in (prepared / "rgb.txt").read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            ts.append(float(s.split()[0]))
    return np.array(ts)


def gt_times(prepared: Path) -> np.ndarray:
    p = prepared / "gt_tum.txt"
    if not p.exists():
        return np.zeros(0)
    a = np.loadtxt(p, comments="#", ndmin=2)
    return a[:, 0] if len(a) else np.zeros(0)


def log_excerpt(log: str | Path | None, n=15) -> str:
    if not log or not Path(log).exists():
        return ""
    lines = Path(log).read_text(errors="replace").splitlines()
    hits = [i for i, l in enumerate(lines) if re.search(r"Traceback|Error|error:|FAIL|failed|Exception|Aborted|core dumped", l)]
    if hits:
        i = hits[-1]
        tb = next((j for j in range(i, -1, -1) if lines[j].startswith("Traceback")), max(0, i - n + 1))
        sel = lines[tb:i + 3][-n * 2:]
    else:
        sel = lines[-n:]
    return "\n".join(sel)


def code_location(text: str) -> str | None:
    """Last 'File "...", line N' of a traceback that lies in this repo."""
    locs = re.findall(r'File "([^"]+)", line (\d+)', text)
    repo_locs = [(f, l) for f, l in locs if str(REPO) in f and "site-packages" not in f] or locs
    if not repo_locs:
        return None
    f, l = repo_locs[-1]
    try:
        f = str(Path(f).relative_to(REPO))
    except ValueError:
        pass
    return f"{f}:{l}"


# =========================================================================== report
class Report:
    def __init__(self, smoke: Path, real_results: Path | None):
        self.S = smoke
        self.prepared = smoke / "data" / "prepared"
        self.results = smoke / "results"
        self.seqs = json.loads((smoke / "sequences.json").read_text())
        self.cells: dict[tuple, Cell] = {}
        self.real_results = real_results
        tp = smoke / "timings.tsv"
        self.T = pd.read_csv(tp, sep="\t") if tp.exists() else pd.DataFrame(
            columns=["step", "system", "sequence", "t_start", "t_end", "rc", "log"])
        self.T["dur_s"] = self.T["t_end"] - self.T["t_start"]
        self.mismatch: list[str] = []
        self.noticed: list[str] = []
        self.frames_dir = smoke / "report_frames"

    def cell(self, sid, system, step) -> Cell:
        return self.cells.setdefault((sid, system, str(step)), Cell())

    def timing(self, step, system, seq):
        r = self.T[(self.T["step"].astype(str) == str(step)) & (self.T["system"] == system) & (self.T["sequence"] == seq)]
        return r.iloc[-1] if len(r) else None

    def guard(self, sid, system, step, fn, *args):
        try:
            fn(*args)
        except Exception as ex:  # noqa: BLE001 - a broken check is reported, never stops the report
            self.cell(sid, system, step).add(False, f"check itself crashed: {type(ex).__name__}: {ex}",
                                             fix="see traceback in report.json",
                                             log=None)
            self.cell(sid, system, step).items[-1]["traceback"] = traceback.format_exc()

    # ------------------------------------------------------------------ step 1
    def step1(self, s):
        sid, P, c = s["id"], self.prepared / s["id"], self.cell(s["id"], "-", 1)
        t = self.timing(1, "-", sid)
        if t is not None and t["rc"] != 0:
            c.add(False, f"prepare_sequence.py exit {t['rc']}", log=t["log"],
                  fix="see log; prepare_sequence.py raises on missing raw files / non-square pixels")
        meta_p = P / "meta.yaml"
        if not meta_p.exists():
            c.add(False, f"{meta_p} missing (preparation incomplete)", log=t["log"] if t is not None else None)
            return
        m = yaml.safe_load(meta_p.read_text())
        c.add(m.get("undistortion_version") == PREP_VERSION,
              f"meta.yaml undistortion_version = {m.get('undistortion_version')} (expected {PREP_VERSION})")
        Kin, Kout = np.array(m["calibration_in"]["K"], float), np.array(m["K_out"], float)
        c.add(bool(np.allclose(Kin, Kout, rtol=1e-9, atol=1e-9)),
              f"K_out {Kout.round(4).tolist()} == input K {Kin.round(4).tolist()} (model {m['calibration_in']['model']})")
        dev = abs(Kout[0] / Kout[1] - 1)
        c.add(dev < 0.01, f"|fx/fy - 1| = {dev:.4f} (< 0.01)")
        # version 3: camera.json = the dataset calibration; every system gets the distortion in its own format
        cam_p = P / "camera.json"
        if not cam_p.exists():
            c.add(False, f"{cam_p} missing (prepared by an older version?)")
            return
        cam = json.loads(cam_p.read_text())
        D = [float(v) for v in cam["D"]]
        Din = [float(v) for v in m["calibration_in"].get("D") or []]
        c.add(bool(np.allclose(cam["K"], Kout, atol=1e-9)) and (D == Din or not any(Din)),
              f"camera.json {cam['model']} K == K_out, D {D} == dataset D")
        orb = (P / "orbslam3.yaml").read_text()
        val = {k: float(v) for k, v in re.findall(r"^(Camera1\.\w+):\s*([-\d.eE]+)", orb, re.M)}
        ctype = (re.search(r'^Camera\.type:\s*"?(\w+)"?', orb, re.M) or [None, None])[1]
        if cam["model"] == "equidistant":
            want_type, keys, want_d = "KannalaBrandt8", ("k1", "k2", "k3", "k4"), D[:4]
        else:
            keys = ("k1", "k2", "p1", "p2") + (("k3",) if len(D) > 4 else ())
            want_type, want_d = "PinHole", (D or [0.0] * 4)
        dist = [val.get(f"Camera1.{k}", math.nan) for k in keys]
        c.add(ctype == want_type and bool(np.allclose(dist, want_d, atol=1e-7)),
              f"orbslam3.yaml {ctype} distortion {dist} (expected {want_type} {want_d}: ORB-SLAM3 undistorts natively)")
        Korb = np.array([val.get(f"Camera1.{k}", math.nan) for k in ("fx", "fy", "cx", "cy")])
        c.add(bool(np.allclose(Korb, Kout, atol=1e-5)), f"orbslam3.yaml K == K_out")
        # radtan: K + D (DPVO / DROID-SLAM / MASt3R-SLAM undistort themselves); pinhole and fisheye: K only
        # (fisheye: the wrappers undistort with eval/prep/fisheye.py, target K = K_out)
        want = list(Kout) + (D if cam["model"] == "radtan" else [])
        kc = [float(x) for x in (P / "calib.txt").read_text().split()]
        c.add(len(kc) == len(want) and bool(np.allclose(kc, want, atol=1e-6)),
              f"calib.txt {len(kc)} values == K_out" + (" + D" if cam["model"] == "radtan" else " (no D)"))
        mc = yaml.safe_load((P / "mast3r_calib.yaml").read_text())["calibration"]
        c.add(len(mc) == len(want) and bool(np.allclose(mc, want, atol=1e-6)),
              f"mast3r_calib.yaml {len(mc)} values == K_out" + (" + D" if cam["model"] == "radtan" else " (no D)"))
        if cam["model"] == "equidistant":
            c.add(None, "fisheye: ORB-SLAM3 KannalaBrandt8 natively; DPV-SLAM / MASt3R-SLAM get images remapped by "
                        "eval/prep/fisheye.py to the Kalibr K (meta.json wrapper_undistortion: target K, fx/fy, FOV)")
        ts = frames_of(P)
        c.add(len(ts) == m.get("n_frames"), f"rgb.txt {len(ts)} frames == meta n_frames {m.get('n_frames')}")
        if s["group"] == "C":
            c.add(len(ts) == s.get("n_frames_expected"), f"subset: {len(ts)} frames (expected {s.get('n_frames_expected')})")
        import cv2
        files = [l.split()[1] for l in (P / "rgb.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
        for f in (files[0], files[-1]):
            c.add((P / f).is_symlink(), f"{f} is a link to the raw image (nothing resampled)")
            img = cv2.imread(str(P / f), cv2.IMREAD_UNCHANGED)
            ok = img is not None and img.shape[1] == m["calibration_in"]["width"] and img.shape[0] == m["calibration_in"]["height"]
            c.add(ok, f"{f} decodes, {None if img is None else img.shape[1::-1]} == calib size")
        # static verification (eval/checks/verify_pipeline.py)
        rows = self.verify_rows()
        mine = [r for r in rows if r.get("sequence") == sid]
        if not rows:
            tv = self.timing("1v", "-", "all")
            c.add(False, "verify_pipeline.py wrote no report", log=tv["log"] if tv is not None else None)
        else:
            bad = [r for r in mine if r["status"] == "FAIL"]
            st = pd.Series([r["status"] for r in mine]).value_counts().to_dict()
            c.add(not bad, f"verify_pipeline --static-only: {st}" + (
                "; FAIL: " + "; ".join(f"{r['check']} [{r['system']}] exp {r['expected']} got {r['measured']}" for r in bad[:6])
                if bad else ""), fix="see checks/verify_static_*.md")

    def step1_verify_global(self, sid):
        """verify_pipeline rows not tied to one sequence (code checks, DPV-SLAM / MASt3R-SLAM input path, gauge
        fix), reported once, on the A sequence."""
        c = self.cell(sid, "-", 1)
        rows = [r for r in self.verify_rows() if r.get("sequence") in ("-", "", None)]
        st = pd.Series([r["status"] for r in rows]).value_counts().to_dict() if rows else {}
        bad = [r for r in rows if r["status"] == "FAIL"]
        c.add(not bad, f"verify_pipeline global rows (not per sequence): {st}" + (
            "; FAIL: " + "; ".join(f"{r['check']} [{r['system']}]: {r['measured']}" for r in bad[:4]) if bad else ""),
            fix="verify_pipeline.py reads <repo>/results/** for these rows, not the data root: with no runs there a "
                "'0/0 files' row should be SKIPPED, not FAIL")

    def verify_rows(self):
        if not hasattr(self, "_vrows"):
            js = sorted((self.S / "checks").glob("verify_static_*.json"))
            self._vrows = json.loads(js[-1].read_text()).get("rows", []) if js else []
        return self._vrows

    def step1_same_input(self, s):
        """A: same images and K for every system (run meta.json written by meta_setup.py)."""
        c, P = self.cell(s["id"], "-", 1), self.prepared / s["id"]
        Kout = np.array(yaml.safe_load((P / "meta.yaml").read_text())["K_out"], float)
        cam = json.loads((P / "camera.json").read_text()) if (P / "camera.json").exists() else {}
        want = hashlib.sha256((P / "rgb.txt").read_bytes()).hexdigest()
        h = hashlib.sha256()
        for line in (P / "rgb.txt").read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                h.update((P / line.split()[1]).read_bytes())
        c.add(None, f"image manifest sha256 {h.hexdigest()[:16]}… (all systems read this one folder {P})")
        for sysn in SYSTEMS:
            mp = self.results / sysn / s["id"] / "run_1" / "out" / "meta.json"
            if not mp.exists():
                c.add(False if sysn == "orbslam3" else "SKIPPED", f"{sysn}: no run_1 meta.json, input not comparable")
                continue
            m = json.loads(mp.read_text())
            c.add(m.get("frames_sha256") == want, f"{sysn}: frames_sha256 (rgb.txt) == prepared rgb.txt")
            model = cam.get("model")
            exp_u = ("none" if model == "pinhole" else
                     "wrapper" if model == "equidistant" and sysn != "orbslam3" else "system")
            c.add(m.get("camera_model") == model and m.get("undistortion") == exp_u,
                  f"{sysn}: meta.json camera_model {m.get('camera_model')}, undistortion {m.get('undistortion')} "
                  f"(expected {model}, {exp_u})")
            if exp_u == "wrapper":
                w = m.get("wrapper_undistortion") or {}
                c.add(bool(w) and bool(np.allclose(w.get("K_target", [np.nan] * 4), Kout, atol=1e-6)),
                      f"{sysn}: wrapper_undistortion K_target {w.get('K_target')}, fx/fy {w.get('fx_fy')}, "
                      f"hfov {w.get('hfov_deg')} deg")
            Kin = np.array([m.get(k) if m.get(k) is not None else np.nan for k in ("input_fx", "input_fy", "input_cx", "input_cy")], float)
            if sysn == "mast3r":
                c.add(bool(m.get("calibrated")), f"mast3r: calibrated={m.get('calibrated')}, works with K_frame "
                      f"{Kin.round(3).tolist()} at {m.get('input_width')}x{m.get('input_height')} (resized from K_out)")
            else:
                c.add(bool(np.allclose(Kin, Kout, atol=1e-3)), f"{sysn}: input K {Kin.round(3).tolist()} == K_out")

    # ------------------------------------------------------------------ step 2
    def step2(self, s):
        sid, P, c = s["id"], self.prepared / s["id"], self.cell(s["id"], "-", 2)
        if not (P / "meta.yaml").exists():
            c.add(False, "not prepared (see step 1)")
            return
        m = yaml.safe_load((P / "meta.yaml").read_text())
        from eval import gt_convert
        from eval.causes.sequence_signals import GT_FRAME
        fmt = m["entry"]["format"]
        g, ts = gt_times(P), frames_of(P)
        if len(g) == 0:
            c.add(False, "gt_tum.txt missing or empty")
            return
        gs = np.sort(g)
        j = np.clip(np.searchsorted(gs, ts), 1, len(gs) - 1)
        dt = np.minimum(np.abs(ts - gs[j - 1]), np.abs(ts - gs[j]))
        inr = (ts >= gs[0]) & (ts <= gs[-1])
        c.add(m.get("gt_version", 1) == gt_convert.gt_version(fmt), f"gt_version {m.get('gt_version', 1)} (current {gt_convert.gt_version(fmt)})")
        c.add(float(inr.mean()) >= 0.5, f"{len(g)} GT poses; {int(inr.sum())}/{len(ts)} frames in the GT time range "
              f"(meta frames_in_gt_range {m.get('frames_in_gt_range')})")
        c.add(None, f"association: {int((dt <= GT_ASSOC_S).sum())}/{len(ts)} frames with a GT pose within "
              f"{GT_ASSOC_S * 1e3:.0f} ms; max gap {dt.max():.4f} s overall, {dt[inr].max() if inr.any() else math.nan:.4f} s in range")
        c.add(None, f"GT frame: {GT_FRAME.get(m['entry']['dataset'], 'not documented')}; T_body_cam={m['entry'].get('T_body_cam')}")
        sm = self.results / "signals_v2" / f"{sid}.meta.json"
        if sm.exists():
            ep = json.loads(sm.read_text()).get("epipolar", {})
            st = ep.get("status")
            c.add(False if st == "FAIL" else (True if st == "PASS" else None),
                  f"epipolar check of the GT against the prepared images: {st} "
                  f"(median {ep.get('median_px_slow_half')} px, gate {ep.get('gate_px')} px, {ep.get('n_pairs')} pairs)",
                  fix="GT not in the camera frame of the images or not synchronised: check eval/gt_convert.py for this format")
        else:
            c.add(None, "no signals_v2 meta.json: epipolar check of the GT frame not available")

    # ------------------------------------------------------------------ step 8
    def step8(self, s):
        sid, P, c = s["id"], self.prepared / s["id"], self.cell(s["id"], "-", 8)
        t = self.timing(8, "-", sid)
        f = self.results / "signals_v2" / f"{sid}.csv"
        if t is not None and t["rc"] != 0:
            c.add(False, f"eval.causes.sequence_signals exit {t['rc']}", log=t["log"])
        if not f.exists():
            c.add(False, f"{f} missing", log=t["log"] if t is not None else None)
            return
        from eval.causes.sequence_signals import Z_SPEC
        D = pd.read_csv(f)
        ts = frames_of(P)
        c.add(len(D) == len(ts), f"{len(D)} rows == {len(ts)} images")
        c.add(bool((D["frame_idx"].to_numpy() == np.arange(len(D))).all()), "frame_idx contiguous")
        meta = json.loads((f.with_suffix(".meta.json")).read_text()) if f.with_suffix(".meta.json").exists() else {}
        off = float(meta.get("gt_time_offset_s") or 0.0)
        g = gt_times(P)
        gt_cols = [x for x in D.columns if x.startswith("gt_")]
        if len(g):
            tq = D["timestamp"].to_numpy() + off
            outside = (tq < g.min()) | (tq > g.max())
            bad = [col for col in gt_cols if D.loc[outside, col].notna().any()]
            c.add(not bad, f"GT columns NaN on the {int(outside.sum())} frames outside the GT range"
                  + (f"; not NaN: {bad}" if bad else ""))
            fin = D.loc[~outside, "gt_w_dps"].notna().mean() if (~outside).any() else math.nan
            c.add(None, f"gt_w_dps finite on {fin:.0%} of the frames inside the GT range")
        else:
            c.add(all(D[col].isna().all() for col in gt_cols), "no GT: every gt_* column NaN")
        bad, n = [], 0
        for name, (sign, _tr, _ms) in Z_SPEC.items():
            z = f"z_{name}"
            if name in D and z in D:
                ok = D[[name, z]].dropna()
                if len(ok) < 5 or ok[name].nunique() < 3:
                    continue
                rho = ok[name].corr(ok[z], method="spearman")
                n += 1
                if not (np.sign(rho) == sign and abs(rho) > 0.9):
                    bad.append(f"{name}: spearman(raw, z) = {rho:.2f}, spec sign {sign:+d}")
        c.add(not bad, f"z-score signs consistent with Z_SPEC on {n} signals" + (f"; {bad}" if bad else ""),
              fix="eval/causes/sequence_signals.py robust_z / Z_SPEC sign")
        if meta.get("epipolar"):
            c.add(None, f"epipolar gate: {meta['epipolar'].get('status')}")

    # ------------------------------------------------------------------ steps 3-6 per run
    def run_dir(self, sysn, sid, r):
        return self.results / sysn / sid / f"run_{r}"

    def step3(self, sysn, sid, r, Kout):
        c, rd = self.cell(sid, sysn, 3), self.run_dir(sysn, sid, r)
        tag = f"run_{r}"
        t = self.timing(3, sysn, f"{sid}#run_{r}")
        st = read_kv(rd / "out" / "status.txt")
        if not st:
            c.add(False, f"{tag}: no status.txt", log=t["log"] if t is not None else None)
            return
        expect_noinit = sid == NEVER_INIT
        ok = st.get("exit_code") == "0" and (st.get("status") == "ok" or (expect_noinit and st.get("status") == "no_trajectory"))
        c.add(ok, f"{tag}: status={st.get('status')} exit_code={st.get('exit_code')} runtime_s={st.get('runtime_s')}"
              + (" (never initialises: no trajectory expected)" if expect_noinit else ""),
              log=(rd / "out" / "stdout.log"), fix="see stdout.log of the run")
        mp = rd / "out" / "meta.json"
        if not mp.exists():
            c.add(False, f"{tag}: out/meta.json missing", log=rd / "out" / "stdout.log")
            return
        m = json.loads(mp.read_text())
        spec = m.get("system_specific") or {}
        req = {"system": find_key(m, "system") or ("orbslam3" if "program" in m else None),
               "system_commit": m.get("system_commit"), "bench_commit": m.get("bench_commit"),
               "config": m.get("settings") or spec.get("config"),
               "undistortion_version": m.get("undistortion_version"),
               "K (input_fx/fy/cx/cy)": [m.get(k) for k in ("input_fx", "input_fy", "input_cx", "input_cy")],
               "runtime_s": m.get("runtime_s") or spec.get("runtime_s")}
        if sysn in ("dpvo", "mast3r"):
            req["weights_sha256"] = find_key(m, "weights_sha256")
        if sysn == "dpvo":
            req["seed"] = spec.get("seed")
        if sysn == "mast3r":     # K_frame (resized K MASt3R-SLAM works with) = input_* / system_specific.input
            req["K_frame (input_fx/fy/cx/cy)"] = req.pop("K (input_fx/fy/cx/cy)")
        missing = [k for k, v in req.items() if v is None or v == "" or (isinstance(v, list) and any(x is None for x in v))]
        c.add(not missing, f"{tag}: meta.json has {', '.join(k for k in req if k not in missing)}"
              + (f"; MISSING {missing}" if missing else ""),
              fix="add the missing keys in the runner (jobs/scripts/*_run.py) or jobs/scripts/meta_setup.py")
        c.add(req["undistortion_version"] == PREP_VERSION,
              f"{tag}: meta.json undistortion_version = {req['undistortion_version']} (expected {PREP_VERSION})")
        if sysn == "orbslam3":
            c.add(None, f"{tag}: ORB-SLAM3 has no seed (not in meta.json); exit status only in status.txt")
        if sysn == "mast3r":
            c.add(None, f"{tag}: no seed: jobs/scripts/mast3r_run.py neither sets nor records one")
            self.mismatch.append("MASt3R-SLAM has no seed: jobs/scripts/mast3r_run.py and the fork's main.py set none "
                                 "(not in meta.json); runs are not seeded like DPV-SLAM (seed = RUN_ID - 1).")
        if sysn in ("orbslam3", "dpvo"):
            K = np.array([x if x is not None else np.nan for x in req["K (input_fx/fy/cx/cy)"]], float)
            c.add(bool(np.allclose(K, Kout, atol=1e-3)), f"{tag}: meta.json K {K.round(3).tolist()} == prepared K_out")
        if sysn == "orbslam3":
            c.add((rd / "out" / "traj_refined.txt").exists() or expect_noinit, f"{tag}: --refine: traj_refined.txt "
                  f"{'present' if (rd / 'out' / 'traj_refined.txt').exists() else 'absent'}; meta.json refinement block "
                  f"{'present' if find_key(m, 'refinement') is not None or 'refinement' in m else 'absent'}")
            argv = " ".join(map(str, m.get("argv") or []))
            c.add("--refine" in argv or expect_noinit, f"{tag}: mono_tum argv has --refine: {'--refine' in argv}")
        if sysn == "dpvo":
            lc = (spec.get("config") or {}).get("LOOP_CLOSURE")
            c.add(spec.get("stride") == 1, f"{tag}: stride = {spec.get('stride')}")
            c.add(lc is True, f"{tag}: system_specific.config.LOOP_CLOSURE = {lc}")
            c.add(req.get("seed") == r - 1, f"{tag}: seed = {req.get('seed')} (RUN_ID - 1 = {r - 1})")
            gl = rd / "out" / "gauge_log.csv"
            n = len(pd.read_csv(gl)) if gl.exists() else 0
            c.add(n > 0, f"{tag}: gauge_log.csv {n} rows")
        if sysn == "mast3r":
            cfg = str(req.get("config"))
            c.add("eval_calib" in cfg, f"{tag}: config {cfg}")
            c.add(m.get("calibrated") is True, f"{tag}: calibrated = {m.get('calibrated')}")
            c.add(None, f"{tag}: subsample {find_key(spec, 'subsample')} (eval_calib default: not every frame is tracked)")

    def step4(self, sysn, sid, r, n_img):
        c, rd = self.cell(sid, sysn, 4), self.run_dir(sysn, sid, r)
        tag = f"run_{r}"
        t = self.timing(3, sysn, f"{sid}#run_{r}")
        log = Path(t["log"]) if t is not None else None
        txt = log.read_text(errors="replace") if log and log.exists() else ""
        for pat in ("output check failed", "post-processing failed", "traj_online failed", "sequence signals failed"):
            if f"[run_one] {pat}" in txt:
                c.add(False, f"{tag}: run_one.sh: '{pat}'", log=log, fix=code_location(txt) or "see log")
        fe = rd / "eval" / "frames_eval.csv"
        if not fe.exists():
            c.add(False, f"{tag}: eval/frames_eval.csv missing", log=log)
            return
        F = pd.read_csv(fe, nrows=5)
        nrows = sum(1 for _ in open(fe)) - 1
        need = ["frame_idx", "timestamp", "state", "map_id_online", "map_id_final", "pose_valid", "events",
                "is_keyframe", "ate_final_m", "ate_online_m", "ate_kf_m"]
        if sysn == "orbslam3":
            need += ["tx_refined", "in_refined", "ate_refined_m"]
        miss = [x for x in need if x not in F.columns]
        no_ref_ok = sysn == "orbslam3" and sid == NEVER_INIT and set(miss) <= {"in_refined", "ate_refined_m", "tx_refined"}
        c.add(not miss or no_ref_ok, f"{tag}: frames_eval.csv {nrows} rows ({n_img} images), columns ok"
              + (f"; MISSING {miss}" if miss else ""))
        c.add(nrows == n_img, f"{tag}: one row per image ({nrows} vs {n_img})")
        c.add(None, f"{tag}: online/final poses: frames_eval.csv has errors and aligned final positions (al_tx...), "
                    f"raw poses in out/poses_per_image.csv / traj_final.txt")
        kf = rd / "out" / "traj_kf.txt"
        c.add(kf.exists() and (kf.stat().st_size > 0 or sid == NEVER_INIT), f"{tag}: traj_kf.txt "
              f"{kf.stat().st_size if kf.exists() else 'missing'} B")
        mp = rd / "eval" / "metrics.json"
        if not mp.exists():
            c.add(False, f"{tag}: eval/metrics.json missing", log=log)
            return
        M = json.loads(mp.read_text())
        ate = M.get("ate", {})
        keys = ["final", "kf", "online"] + (["refined"] if sysn == "orbslam3" else [])
        vals = {k: ((ate.get(k) or {}).get("largest_map") or {}).get("rmse") for k in keys}
        has = [k for k in keys if k in ate]
        c.add(set(has) == set(keys) or (sid == NEVER_INIT),
              f"{tag}: ATE rmse {', '.join(f'{k}={v if v is None else round(v, 4)}' for k, v in vals.items())}")
        c.add("refined_eval" in M or sysn != "orbslam3" or sid == NEVER_INIT,
              f"{tag}: refined_eval (shared alignment sa_* / anch_*) {'present' if 'refined_eval' in M else 'absent'}")
        cov = M.get("coverage", {})
        c.add(bool(cov), f"{tag}: coverage final={cov.get('final')} init_frame={cov.get('init_frame')}; "
              f"maps={ate.get('final', {}).get('n_maps')}; event counts={json.dumps(M.get('counts'))[:200]}")
        sd = rd / "eval" / "scale_drift.json"
        srun = find_key(json.loads(sd.read_text()), "S_run") if sd.exists() else None
        c.add(sd.exists(), f"{tag}: S_run = {srun} (eval/scale_drift.json; not in metrics.json)")
        if sid == NEVER_INIT:
            c.add(True, f"{tag}: never initialised: post-processing finished, ATE {vals.get('final')} (no crash)")
        if sysn == "dpvo":
            self.dpvo_gauge(c, rd, tag)

    def dpvo_gauge(self, c, rd, tag):
        from eval.runs.io import load_run
        from eval.run_format import read_frame_list
        sid = "/".join(rd.parts[-3:-1])
        run = load_run(rd, read_frame_list(self.prepared / sid))
        c.add(run.online_gauge == "corrected", f"{tag}: online poses mapped into the final gauge: {run.online_gauge}")
        F = run.frames
        on = F[["tx", "ty", "tz"]].to_numpy(float)
        valid = F["pose_valid"].to_numpy(bool) & np.isfinite(on).all(1)
        fin = np.full_like(on, np.nan)
        if run.final is not None and len(run.final.idx):
            k = run.final.idx >= 0
            fin[run.final.idx[k]] = run.final.xyz[k]
        both = valid & np.isfinite(fin).all(1)
        i = np.where(both[1:] & both[:-1])[0]
        if len(i) < 10:
            c.add(False, f"{tag}: too few consecutive frames with online and final pose ({len(i)})")
            return
        so = np.linalg.norm(on[i + 1] - on[i], axis=1)
        sf = np.linalg.norm(fin[i + 1] - fin[i], axis=1)
        ratio = float(np.median(so[sf > 0] / sf[sf > 0]))
        c.add(0.8 <= ratio <= 1.25, f"{tag}: online/final step-length ratio median {ratio:.3f} "
              f"(sum ratio {so.sum() / sf.sum():.3f}, {len(i)} steps)",
              fix="eval/runs/dpvo_gauge.py map_to_final_gauge: gauge_log convention")

    def step5(self, sysn, sid, r):
        c, rd = self.cell(sid, sysn, 5), self.run_dir(sysn, sid, r)
        seq = sid.split("/")[1]
        stem = f"{seq}_run{r}"
        pl = rd / "eval" / "plots"
        for name in (f"trajectory_trans_{stem}.png", f"trajectory_rot_{stem}.png", f"timeline_{stem}.png", f"cause_{stem}.png",
                     f"cause_heatmap_{stem}.png", f"cause_profile_{stem}.png"):
            ok, msg = png_ok(pl / name)
            if not ok and sid == NEVER_INIT and name.startswith("trajectory"):
                c.add(None, f"run_{r}: {msg} (never initialised: no trajectory to draw)")
            else:
                c.add(ok, f"run_{r}: {msg}", log=self.cause_log(sid) if name.startswith("cause") else None)
        ok, msg = nonempty(rd / "eval" / "scale_windows.csv")
        c.add(ok or sid == NEVER_INIT, f"run_{r}: {msg} (data of the timeline's scale panel; panel itself: visual check)")

    def cause_log(self, sid):
        t = self.timing("5c", "all", sid)
        return t["log"] if t is not None else None

    def step5_sequence(self, sysn, sid):
        c, d = self.cell(sid, sysn, 5), self.results / sysn / sid
        for name in ("statusRuns.png", "scaleRuns.png"):
            ok, msg = png_ok(d / name)
            c.add(ok or (sid == NEVER_INIT and name == "scaleRuns.png"), f"sequence: {msg}")
        ok, msg = nonempty(d / "scale_summary.csv")
        c.add(ok or sid == NEVER_INIT, f"sequence: {msg}")
        if (d / "scale_summary.csv").exists():
            cols = pd.read_csv(d / "scale_summary.csv", nrows=1).columns
            c.add(None, f"scale_summary.csv has S_run: {'S_run' in cols}")
        c.add("N/A", "per-sequence trajectory figure: the pipeline has none (per run only)")

    def step6(self, sid, r):
        c, rd = self.cell(sid, "orbslam3", 6), self.run_dir("orbslam3", sid, r)
        t = self.timing(6, "orbslam3", "all")
        comp = rd / "comp"
        mp = comp / "metrics.json"
        if not mp.exists():
            c.add(False if sid != NEVER_INIT else None, f"run_{r}: comp/metrics.json missing"
                  + (" (never initialised: nothing to compare)" if sid == NEVER_INIT else ""),
                  log=t["log"] if t is not None else None)
            return
        M = json.loads(mp.read_text())
        ok, msg = nonempty(comp / "frames_comp.csv")
        c.add(ok, f"run_{r}: {msg}")
        chk = M.get("check", {})
        pf, sm = chk.get("per_frame", {}), chk.get("summary", {})
        c.add(bool(pf.get("ok")), f"run_{r}: own per-frame table check ok={pf.get('ok')} {pf.get('mismatch') or ''}")
        c.add(bool(sm.get("ok")), f"run_{r}: sa_*/anch_* vs summary_runs.csv: ok={sm.get('ok')}, "
              f"{sm.get('n_compared')} fields compared, mismatch {sm.get('mismatch') or 'none'}",
              fix="eval/comp_refined_vs_kf.py check_against_summary vs eval/runs/refined_eval.py")
        seq = sid.split("/")[1]
        for name in (f"unrolled_{seq}_run{r}.png", f"traj_{seq}_run{r}.png"):
            ok, msg = png_ok(comp / "plots" / name)
            c.add(ok, f"run_{r}: {msg}")

    def step6_summary(self, sid):
        c = self.cell(sid, "orbslam3", 6)
        d = self.results / "orbslam3" / "comp_summary"
        for name in ("comp_all_runs.csv", "run_status.csv", "headline.json", "per_sequence_table.csv", "per_sequence_table.md"):
            ok, msg = nonempty(d / name)
            c.add(ok, f"comp_summary: {msg}")
        for name in ("scatter_kf_vs_refined.png", "anchor_methods.png", "excess_error_cdf.png"):
            ok, msg = png_ok(d / name)
            c.add(ok, f"comp_summary: {msg}")

    # ------------------------------------------------------------------ step 7
    def step7(self, sid):
        import cv2
        c = self.cell(sid, "orbslam3", 7)
        t = self.timing(7, "orbslam3", sid)
        if t is not None:
            c.add(t["rc"] == 0, f"run_episodes.sh exit {t['rc']}", log=t["log"])
            txt = Path(t["log"]).read_text(errors="replace") if Path(t["log"]).exists() else ""
            m = re.search(r"\[run_episodes\] (ffmpeg: .*|WARNING: .*)", txt)
            if m:
                c.add(None, m.group(1))
        d = self.results / "orbslam3" / sid / "episodes"
        ep = d / "episodes.csv"
        if not ep.exists():
            c.add(False, f"{ep} missing", log=t["log"] if t is not None else None)
            return
        E = pd.read_csv(ep)
        occ = E["occurrence"].tolist() if "occurrence" in E else "no occurrence column"
        c.add(None, f"{len(E)} episode rows; occurrence {occ[:8] if isinstance(occ, list) else occ}")
        if sid == NEVER_INIT:
            c.add(len(E) == 0, f"never initialised: {len(E)} episodes (expected none)")
        if sid == MANY_EPISODES:
            c.add(len(E) >= 1, f"fr1_floor: {len(E)} episodes (expected >= 1)")
        if len(E) and "occurrence" in E:
            c.add(bool(E["occurrence"].astype(str).str.match(r"^\d+/\d+").all()), "occurrence has the form x/N")
        for name in ("episodes_runs.csv", "summary.csv"):
            ok, msg = nonempty(d / name)
            c.add(ok, msg)
        clips = sorted(d.glob("*.mp4"))
        cr = d / "clips_rendered.csv"
        R = pd.read_csv(cr) if cr.exists() and cr.stat().st_size > 0 else pd.DataFrame()
        if len(E):
            c.add(len(clips) >= 1, f"{len(clips)} clips")
            ok, msg = png_ok(d / f"{sid.split('/')[1]}_contact.png")
            c.add(ok, f"contact sheet: {msg}")
        self.frames_dir.mkdir(exist_ok=True)
        for p in clips[:3]:
            cap = cv2.VideoCapture(str(p))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            codec = "".join(chr((fcc >> 8 * i) & 0xFF) for i in range(4))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
            okf, frame = cap.read()
            cap.release()
            row = R[R.apply(lambda x: str(p.name) in " ".join(map(str, x.values)), axis=1)] if len(R) else R
            want = int(row["n_frames"].iloc[0]) if len(row) and "n_frames" in row else None
            enc = str(row["encoder"].iloc[0]) if len(row) and "encoder" in row else "?"
            h264 = codec.lower() in ("avc1", "h264") or "libx264" in enc
            c.add(okf and h264 and (want is None or abs(n - want) <= 1),
                  f"{p.name}: codec {codec}, {n} frames (clips_rendered {want}), decodes={okf}, encoder {enc}",
                  fix="install imageio-ffmpeg in the eval env (H.264) / see render_videos.find_ffmpeg")
            if okf:
                out = self.frames_dir / f"{p.stem}_mid.png"
                cv2.imwrite(str(out), frame)
                c.add(None, f"{p.name}: middle frame saved to {out} (check the dot / state / timestamp overlay by eye)")
        if len(R) and "keypoints" in R:
            c.add(None, f"keypoint overlay: {R['keypoints'].value_counts().to_dict()} (needs ORB_KEYPOINTS=1 in the run)")

    # ------------------------------------------------------------------ step 9
    def step9(self, sysn, sid, runs):
        c = self.cell(sid, sysn, 9)
        root = self.results / sysn
        t = self.timing(9, sysn, "all")
        if t is not None and t["rc"] != 0:
            c.add(False, f"eval.runs.aggregate exit {t['rc']}", log=t["log"])
        sr = root / "summary_runs.csv"
        if not sr.exists():
            c.add(False, f"{sr} missing", log=t["log"] if t is not None else None)
            return
        R = pd.read_csv(sr)
        ds, seq = sid.split("/")
        mine = R[(R["dataset"] == ds) & (R["sequence"] == seq)]
        c.add(len(mine) == len(runs), f"summary_runs.csv: {len(mine)} rows for {sid} (expected {len(runs)})")
        vers = sorted(R["undistortion_version"].dropna().unique().tolist()) if "undistortion_version" in R else "column missing"
        c.add(vers == [PREP_VERSION], f"summary_runs.csv undistortion_version values {vers} (expected [{PREP_VERSION}])")
        sc = [x for x in R.columns if x in ("S_run", "s_run")]
        c.add(None, f"summary_runs.csv: S_run column {'present' if sc else 'absent'}; "
                    f"{len([x for x in R.columns if x.startswith(('sa_', 'anch_'))])} sa_*/anch_* columns")
        S = pd.read_csv(root / "summary.csv") if (root / "summary.csv").exists() else pd.DataFrame()
        c.add(len(S) and ((S["dataset"] == ds) & (S["sequence"] == seq)).any(), f"summary.csv has {sid}")
        if sysn == "orbslam3":
            x = root / "episodes_orbslam3.xlsx"
            if not x.exists():
                te = self.timing(9, "orbslam3", "episodes")
                c.add(False, f"{x} missing", log=te["log"] if te is not None else None)
            else:
                try:
                    X = pd.read_excel(x, sheet_name=None)
                    ins = any(((df.get("dataset") == ds) & (df.get("sequence") == seq)).any() for df in X.values()
                              if "dataset" in df and "sequence" in df)
                    c.add(ins or sid == NEVER_INIT, f"episodes_orbslam3.xlsx sheets {list(X)}; {sid} listed: {ins}")
                except Exception as ex:  # noqa: BLE001
                    c.add(False, f"episodes_orbslam3.xlsx unreadable: {ex}", fix="pip install openpyxl in the eval env")
        iso = self.isolation()
        c.add(iso[0], iso[1])

    def isolation(self):
        if hasattr(self, "_iso"):
            return self._iso
        msgs, ok = [], True
        a, b = self.S / "git_status_start.txt", self.S / "git_status_end.txt"
        if a.exists() and b.exists():
            new = sorted(set(b.read_text().splitlines()) - set(a.read_text().splitlines()))
            ok &= not new
            msgs.append(f"repo files changed during the smoke test: {new[:10] if new else 'none'}")
        sa, sb = self.S / "snapshot_start.json", self.S / "snapshot_end.json"
        if sa.exists() and sb.exists():
            A, B = json.loads(sa.read_text()), json.loads(sb.read_text())
            ch = sorted(k for k in set(A) | set(B) if A.get(k) != B.get(k))
            ok &= not ch
            msgs.append(f"real results / prepared / signals files changed: {ch[:10] if ch else 'none'} ({len(A)} watched)")
        self._iso = (ok, "isolation: " + "; ".join(msgs) if msgs else "isolation: no snapshots")
        return self._iso


# =========================================================================== build
def build(rep: Report):
    for s in rep.seqs:
        sid = s["id"]
        if s["status"] != "ok":
            for st in (1, 2, 8):
                rep.cell(sid, "-", st).add("SKIPPED", s.get("reason", ""))
            for sysn, runs in EXPECTED_RUNS[s["group"]].items():
                for st in (3, 4, 5, 6, 7, 9):
                    if sysn == "orbslam3" or st not in (6, 7):
                        rep.cell(sid, sysn, st).add("SKIPPED", s.get("reason", ""))
            continue
        rep.guard(sid, "-", 1, rep.step1, s)
        if s["group"] == "A":
            rep.guard(sid, "-", 1, rep.step1_same_input, s)
            rep.guard(sid, "-", 1, rep.step1_verify_global, sid)
        rep.guard(sid, "-", 2, rep.step2, s)
        rep.guard(sid, "-", 8, rep.step8, s)
        P = rep.prepared / sid
        Kout = np.array(yaml.safe_load((P / "meta.yaml").read_text())["K_out"], float) if (P / "meta.yaml").exists() else None
        n_img = len(frames_of(P)) if (P / "rgb.txt").exists() else 0
        for sysn in SYSTEMS:
            runs = EXPECTED_RUNS[s["group"]].get(sysn)
            if not runs:
                continue
            for r in runs:
                if not rep.run_dir(sysn, sid, r).exists():
                    for st in (3, 4, 5):
                        rep.cell(sid, sysn, st).add("SKIPPED" if sysn != "orbslam3" else False,
                                                    f"run_{r} folder missing (run not started; SKIP_GPU or GPU chain failed?)")
                    continue
                rep.guard(sid, sysn, 3, rep.step3, sysn, sid, r, Kout)
                rep.guard(sid, sysn, 4, rep.step4, sysn, sid, r, n_img)
                rep.guard(sid, sysn, 5, rep.step5, sysn, sid, r)
                if sysn == "orbslam3":
                    rep.guard(sid, sysn, 6, rep.step6, sid, r)
            if not any(rep.run_dir(sysn, sid, r).exists() for r in runs):
                for st in (5, 9):
                    rep.cell(sid, sysn, st).add("SKIPPED", "no run of this system (sequence figures / aggregation "
                                                           "not applicable)")
                continue
            rep.guard(sid, sysn, 5, rep.step5_sequence, sysn, sid)
            if sysn == "orbslam3":
                if s["group"] == "A":
                    rep.guard(sid, sysn, 6, rep.step6_summary, sid)
                rep.guard(sid, sysn, 7, rep.step7, sid)
            rep.guard(sid, sysn, 9, rep.step9, sysn, sid, runs)


STATIC_MISMATCH = [
    f"Prepared sequences carry meta.yaml (not meta.json); undistortion_version {PREP_VERSION} is in meta.yaml and, "
    "per run, in out/meta.json (jobs/scripts/meta_setup.py) and out/status.txt.",
    "Version 3: the prepared rgb/ holds links to the raw distorted images; each system undistorts itself "
    "(fisheye in the DPV-SLAM / MASt3R-SLAM wrappers with eval/prep/fisheye.py), so there are no prepared "
    "undistorted images to compare.",
    "scripts/convert/prepare_sequence.py has no frame limit: the 100-frame subsets (C) use a mirrored raw tree "
    "under results_smoke/data/raw whose frame list is cut to 100 rows.",
    "eval/checks/verify_pipeline.py has no 'every 10th frame' option: --pixel-frames N checks the first N frames "
    "(used: 60); the epipolar check always uses N_PAIRS = 100 pairs spread over the sequence. It re-prepares every "
    "sequence (--force) unless --skip-prepare and runs ORB-SLAM3 5x on CPU unless --skip-orb (both set here). It "
    "always adds 'tum fr2/fr3, uzhfpv, eth3d, lamaria, bonn' as SKIPPED 'dataset not on the SSD' (WANTED_OTHER, "
    "hard-coded), whatever is on disk.",
    "Steps 3, 4 and 5 are one command: jobs/scripts/run_one.sh runs the system, check_outputs, derive_online and "
    "postprocess (tables, figures and, if signals_v2 exists, cause figures). Cause figures are redone by "
    "jobs/causes/run_causes.sh (STEPS=2) after the episodes.",
    "There is no per-sequence trajectory figure: trajectories are per run (eval/plots/trajectory_trans_<seq>_run<n>.png, trajectory_rot_<seq>_run<n>.png); "
    "per sequence there are statusRuns.png, scaleRuns.png and scale_summary.csv.",
    "S_run is in <run>/eval/scale_drift.json and <sequence>/scale_summary.csv, not in metrics.json.",
    "ORB-SLAM3 has no seed; no meta.json has an exit status (status.txt has exit_code). The prepared K is in "
    "meta.json as input_fx/fy/cx/cy (no 'K' key); MASt3R-SLAM's K_frame is in system_specific.input.",
    "Two signal sets exist: the per-sequence signals of frames_eval.csv (eval/sequence_signals.py -> "
    "<prepared>/sequence_signals.csv, repo signals/) and the cause signals (eval/causes/sequence_signals.py -> "
    "$RESULTS_ROOT/signals_v2/). The checklist mentions only signals_v2.",
    "Episodes, cause figures and the refined-vs-keyframes comparison are separate jobs (jobs/episodes, jobs/causes, "
    "python -m eval.comp_refined_vs_kf); jobs/run_dataset.sh runs prepare, runs and aggregate only.",
    "MASt3R-SLAM's eval_calib config subsamples (every 2nd frame), so 'stride 1' holds only for DPV-SLAM.",
]

STATIC_NOTICED = [
    "jobs/run_dataset.sh checks that each submodule is at the recorded commit; run_one.sh (and run.sbatch / "
    "submit_all.sh) checks only that the ORB-SLAM3 build is newer than its sources.",
    "Hard-coded paths: SNAGA_STORAGE=/data/storage/vamr_2026_1 (jobs/common.sh); verify_pipeline.py reads "
    "<repo>/results/** directly (old-K search, DPV-SLAM gauge section, orbslam3/summary_runs.csv) whatever "
    "RESULTS_ROOT is, and its EXPECTED_K / MAST3R_EXPECTED cover EuRoC and TUM only.",
    "comp_refined_vs_kf must run after eval.runs.aggregate (it checks against summary_runs.csv): an ordering "
    "nobody enforces.",
    "Episode videos draw ORB-SLAM3 keypoints only if the run was made with ORB_KEYPOINTS=1 (mono_tum "
    "--dump_keypoints); jobs/run_dataset.sh does not set it, so benchmark clips have no keypoints.",
    "The ffmpeg used for the clips depends on the environment (PATH / module / imageio-ffmpeg / OpenCV fallback); "
    "jobs/episodes/README.md says it is not verified on the cluster yet: see the encoder in step 7.",
    "Cause signals are written by a separate job while run_one.sh's postprocess reads them: if both run at once "
    "the figures may be made from a partial CSV or skipped (here they are redone afterwards).",
    "results_smoke/ is not in .gitignore (it shows as untracked in the repo).",
]


def write(rep: Report):
    S = rep.S
    seq_ids = [s["id"] for s in rep.seqs]
    cols = [("-", "1"), ("-", "2"), ("-", "8")] + [(sy, st) for sy in SYSTEMS for st in ("3", "4", "5", "6", "7", "9")
                                                    if not (sy != "orbslam3" and st in ("6", "7"))]
    grp = {s["id"]: s["group"] for s in rep.seqs}
    env = (S / "environment.txt").read_text() if (S / "environment.txt").exists() else "(environment.txt missing)"
    md = ["# End-to-end smoke test", "", "## Commits and environment", "", "```", env.strip(), "```", ""]
    md += ["## Matrix", "", "Cells: PASS / FAIL / SKIPPED / N/A. Steps 1, 2 and 8 do not depend on the system "
           "(column '-'). 6 and 7 are ORB-SLAM3 only.", ""]
    md.append("| sequence | grp | " + " | ".join(f"{sy}·{st}" for sy, st in cols) + " |")
    md.append("|" + "---|" * (len(cols) + 2))
    matrix = {}
    for sid in seq_ids:
        row = []
        for sy, st in cols:
            cl = rep.cells.get((sid, sy, st))
            v = cl.status if cl else "N/A"
            if v == "SKIPPED" and cl:
                v = "SKIPPED"
            row.append(v)
            matrix.setdefault(sid, {})[f"{sy}.{st}"] = v
        md.append(f"| {sid} | {grp[sid]} | " + " | ".join(row) + " |")
    md += ["", "SKIPPED reasons:", ""]
    for (sid, sy, st), cl in sorted(rep.cells.items()):
        if cl.status == "SKIPPED":
            md.append(f"- {sid} {sy} step {st}: " + "; ".join(i["msg"] for i in cl.items if i["status"] == "SKIPPED"))
    md += ["", "## Failures", ""]
    nfail = 0
    for (sid, sy, st), cl in sorted(rep.cells.items()):
        for it in cl.items:
            if it["status"] != "FAIL":
                continue
            nfail += 1
            ex = log_excerpt(it["log"]) if it["log"] else ""
            loc = code_location(ex) if ex else None
            md += [f"### {sid} · {sy} · step {st}", "", f"- check: {it['msg']}"]
            if it["log"]:
                md.append(f"- log: `{it['log']}`")
            if loc:
                md.append(f"- code: `{loc}`")
            if it.get("traceback"):
                md += ["- report check crashed:", "", "```", it["traceback"].strip()[-1500:], "```"]
            if ex:
                md += ["", "```", ex[-2500:], "```"]
            md += [f"- proposed fix (suggestion only): {it['fix'] or 'see log excerpt'}", ""]
    if not nfail:
        md.append("none")
    md += ["", "## Details per cell", ""]
    for (sid, sy, st), cl in sorted(rep.cells.items()):
        md.append(f"<details><summary>{sid} · {sy} · step {st}: {cl.status}</summary>\n")
        md += [f"- {i['status']}: {i['msg']}" for i in cl.items]
        md.append("\n</details>")
    # runtimes
    T = rep.T.copy()
    md += ["", "## Runtime", ""]
    wall = read_kv(S / "wall.txt").get("wall_s")
    md.append(f"Wall clock of the whole smoke test: {int(wall) / 60:.1f} min" if wall else "Wall clock: unknown")
    mem = S / "mem.tsv"
    if mem.exists() and mem.stat().st_size:
        Mm = pd.read_csv(mem, sep="\t", header=None, names=["t", "avail_mb"])
        md.append(f"\nAvailable RAM: min {Mm['avail_mb'].min()} MB, start {Mm['avail_mb'].iloc[0]} MB "
                  f"(peak use by the smoke test ~{Mm['avail_mb'].iloc[0] - Mm['avail_mb'].min()} MB; mem.tsv)")
    if len(T):
        T["sequence"] = T["sequence"].astype(str)
        G = T.groupby(["step", "system"]).agg(n=("dur_s", "size"), sum_s=("dur_s", "sum"), max_s=("dur_s", "max"),
                                              failed=("rc", lambda x: int((x != 0).sum()))).reset_index()
        md += ["", "| step | system | jobs | sum [s] | longest [s] | rc != 0 |", "|---|---|---|---|---|---|"]
        md += [f"| {r.step} | {r.system} | {r.n} | {r.sum_s:.0f} | {r.max_s:.0f} | {r.failed} |" for r in G.itertuples()]
        md += ["", "| step | system | sequence | s | rc |", "|---|---|---|---|---|"]
        md += [f"| {r.step} | {r.system} | {r.sequence} | {r.dur_s:.0f} | {r.rc} |" for r in T.itertuples()]
    est = estimate(rep)
    md += ["", "Run time of the system alone (status.txt runtime_s) vs run_one.sh total (= run + post-processing):", ""]
    md += est["lines"]
    md += ["", "## Prompt vs pipeline", ""] + [f"- {x}" for x in STATIC_MISMATCH + sorted(set(rep.mismatch))]
    md += ["", "## Noticed, not covered by the checklist", ""] + [f"- {x}" for x in STATIC_NOTICED + rep.noticed]
    (S / "report.md").write_text("\n".join(md) + "\n")
    js = dict(environment=env, matrix=matrix, columns=[f"{a}.{b}" for a, b in cols],
              cells={f"{a}|{b}|{c}": dict(status=cl.status, items=cl.items) for (a, b, c), cl in rep.cells.items()},
              timings=T.drop(columns=["log"], errors="ignore").to_dict("records"), estimate=est,
              prompt_vs_pipeline=STATIC_MISMATCH + sorted(set(rep.mismatch)), noticed=STATIC_NOTICED + rep.noticed,
              sequences=rep.seqs)
    (S / "report.json").write_text(json.dumps(js, indent=2, default=str))
    n = pd.Series([cl.status for cl in rep.cells.values()]).value_counts().to_dict()
    print(f"[report] {S / 'report.md'}  cells {n}, {nfail} failed checks")


def estimate(rep: Report) -> dict:
    lines, per_frame = [], {}
    for sysn in SYSTEMS:
        for st in sorted((rep.results / sysn).glob("*/*/run_*/out/status.txt")):
            kv = read_kv(st)
            rd = st.parent.parent
            sid = "/".join(rd.parts[-3:-1])
            t = rep.timing(3, sysn, f"{sid}#{rd.name}")
            tot = float(t["dur_s"]) if t is not None else math.nan
            n = int(kv.get("n_frames", 0) or 0)
            rt = float(kv.get("runtime_s", "nan") or "nan")
            lines.append(f"- {sysn} {sid} {rd.name}: {n} frames, system {rt:.0f} s, run_one.sh total {tot:.0f} s "
                         f"(post-processing ~{tot - rt:.0f} s)")
            if n and sid == "tum/fr1_desk":
                per_frame.setdefault(sysn, []).append(tot / n)
    total = 0
    try:
        raw = None
        for l in (rep.S / "environment.txt").read_text().splitlines():
            if l.startswith("SRC_DATA_ROOT:"):
                raw = Path(l.split(":", 1)[1].strip()) / "raw"
        n_all = 0
        for e in load_entries():
            f = raw / e["path"] / e["images"] if raw else None
            if f is not None and f.is_file():
                n_all += sum(1 for l in f.read_text(errors="ignore").splitlines() if l.strip() and not l.startswith("#"))
        total = n_all
    except Exception:  # noqa: BLE001
        pass
    if total and per_frame:
        lines.append("")
        lines.append(f"Rough full rerun (5 runs x {total} frames of every sequence on disk, run_one.sh time per frame "
                     f"of fr1_desk, one job at a time; ORB-SLAM3 is fed at the camera rate so it scales with the "
                     f"sequence duration, not with CPU speed):")
        for k, v in per_frame.items():
            lines.append(f"- {k}: {np.mean(v):.3f} s/frame -> {5 * total * np.mean(v) / 3600:.1f} h sequential")
    return dict(lines=lines, frames_on_disk=total, s_per_frame={k: float(np.mean(v)) for k, v in per_frame.items()})


def cmd_report(a):
    rep = Report(a.smoke_root, a.real_results)
    build(rep)
    write(rep)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("setup")
    p.add_argument("--src-raw", type=Path, required=True)
    p.add_argument("--dst-raw", type=Path, required=True)
    p.add_argument("--full", nargs="*", default=[])
    p.add_argument("--subset-datasets", nargs="*", default=[])
    p.add_argument("--subset-seqs", nargs="*", default=[])
    p.add_argument("--n-subset", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    p = sp.add_parser("snapshot")
    p.add_argument("--real-results", type=Path, default=None)
    p.add_argument("--src-prepared", type=Path, default=None)
    p.add_argument("--repo", type=Path, default=REPO)
    p.add_argument("--out", type=Path, required=True)
    p = sp.add_parser("report")
    p.add_argument("--smoke-root", type=Path, required=True)
    p.add_argument("--real-results", type=Path, default=None)
    a = ap.parse_args(argv)
    {"setup": cmd_setup, "snapshot": cmd_snapshot, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
