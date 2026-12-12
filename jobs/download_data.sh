#!/usr/bin/env bash
# Download the benchmark sequences into $DATA_ROOT/raw/<dataset>/<sequence>/ (layout expected by
# configs/sequences.yaml). Works on any Linux host (GPU server, Euler, WSL); no SLURM needed.
# Download only: run scripts/convert/prepare_sequence.py afterwards.
#
#   DATA_ROOT=/path/with/space jobs/download_data.sh                  # all datasets
#   DATA_ROOT=... jobs/download_data.sh euroc tum                      # selected datasets
#   DATA_ROOT=... EUROC_SEQS="MH_01_easy MH_04_difficult" jobs/download_data.sh euroc
#
# Run it inside tmux/screen (or nohup) on a remote host. Default set = every sequence with
# public ground truth (see the lists below, 182 sequences): ~260 GB of archives (LaMAria 150,
# TUM 45, EuRoC 25, Bonn 16, UZH-FPV 12, ETH3D 6). Each archive is deleted after extraction
# (KEEP_ARCHIVES=1 keeps them), so plan for ~300 GB free.
# Re-running is safe: finished sequences are skipped (.downloaded marker), partial
# downloads are resumed.
#
# Datasets: euroc tum bonn eth3d uzhfpv lamaria (tartanair: on request only, dropped in meeting 2)
# Sequence lists can be overridden per dataset with <DATASET>_SEQS (space separated).
set -uo pipefail

if [[ -z "${DATA_ROOT:-}" ]]; then
    echo "set DATA_ROOT (raw data goes to \$DATA_ROOT/raw, archives to \$DATA_ROOT/downloads)" >&2
    exit 2
fi
RAW="$DATA_ROOT/raw"
DL="$DATA_ROOT/downloads"
mkdir -p "$RAW" "$DL"
FAILED=()
KEEP_ARCHIVES="${KEEP_ARCHIVES:-0}"   # 1: keep the archives in $DATA_ROOT/downloads after extraction

# Default: every sequence that is relevant for the benchmark (archive sizes in brackets).
# EuRoC: all 11 (= the evaluation set of MASt3R-SLAM / DPVO / DROID-SLAM).
EUROC_SEQS="${EUROC_SEQS:-MH_01_easy MH_02_easy MH_03_medium MH_04_difficult MH_05_difficult
    V1_01_easy V1_02_medium V1_03_difficult V2_01_easy V2_02_medium V2_03_difficult}"          # 11 [24.7 GB]
# TUM RGB-D: every sequence with public GT (fr1/fr2/fr3) [45.4 GB]. Not included: the *_validation
# sequences (GT withheld for the online benchmark) and the calibration recordings.
# Paper evaluation set (MASt3R-SLAM / DPVO / DROID-SLAM): the 9 freiburg1 sequences of the first 3 lines.
TUM_SEQS="${TUM_SEQS:-
    rgbd_dataset_freiburg1_360 rgbd_dataset_freiburg1_desk rgbd_dataset_freiburg1_desk2
    rgbd_dataset_freiburg1_floor rgbd_dataset_freiburg1_plant rgbd_dataset_freiburg1_room
    rgbd_dataset_freiburg1_rpy rgbd_dataset_freiburg1_teddy rgbd_dataset_freiburg1_xyz
    rgbd_dataset_freiburg2_360_hemisphere rgbd_dataset_freiburg2_360_kidnap
    rgbd_dataset_freiburg2_coke rgbd_dataset_freiburg2_desk
    rgbd_dataset_freiburg2_desk_with_person rgbd_dataset_freiburg2_dishes
    rgbd_dataset_freiburg2_flowerbouquet rgbd_dataset_freiburg2_flowerbouquet_brownbackground
    rgbd_dataset_freiburg2_large_no_loop rgbd_dataset_freiburg2_large_with_loop
    rgbd_dataset_freiburg2_metallic_sphere rgbd_dataset_freiburg2_metallic_sphere2
    rgbd_dataset_freiburg2_pioneer_360 rgbd_dataset_freiburg2_pioneer_slam
    rgbd_dataset_freiburg2_pioneer_slam2 rgbd_dataset_freiburg2_pioneer_slam3
    rgbd_dataset_freiburg2_rpy rgbd_dataset_freiburg2_xyz rgbd_dataset_freiburg3_cabinet
    rgbd_dataset_freiburg3_large_cabinet rgbd_dataset_freiburg3_long_office_household
    rgbd_dataset_freiburg3_nostructure_notexture_far
    rgbd_dataset_freiburg3_nostructure_notexture_near_withloop
    rgbd_dataset_freiburg3_nostructure_texture_far
    rgbd_dataset_freiburg3_nostructure_texture_near_withloop
    rgbd_dataset_freiburg3_sitting_halfsphere rgbd_dataset_freiburg3_sitting_rpy
    rgbd_dataset_freiburg3_sitting_static rgbd_dataset_freiburg3_sitting_xyz
    rgbd_dataset_freiburg3_structure_notexture_far rgbd_dataset_freiburg3_structure_notexture_near
    rgbd_dataset_freiburg3_structure_texture_far rgbd_dataset_freiburg3_structure_texture_near
    rgbd_dataset_freiburg3_teddy rgbd_dataset_freiburg3_walking_halfsphere
    rgbd_dataset_freiburg3_walking_rpy rgbd_dataset_freiburg3_walking_static
    rgbd_dataset_freiburg3_walking_xyz}"                                                     # 47
# ETH3D: all 61 training sequences (they have GT; the test set has none).
# MASt3R-SLAM's eval_eth3d.sh skips the 6 *_dark ones: recorded in darkness for the depth/IMU
# sensors, the RGB pixels are 0-4 of 255 (only sensor noise), i.e. no visual signal at all.
ETH3D_SEQS="${ETH3D_SEQS:-einstein_dark kidnap_dark plant_dark sofa_dark_1 sofa_dark_2 sofa_dark_3
    cables_1 cables_2 cables_3 camera_shake_1 camera_shake_2 camera_shake_3
    ceiling_1 ceiling_2 desk_3 desk_changing_1 einstein_1 einstein_2 einstein_flashlight
    einstein_global_light_changes_1 einstein_global_light_changes_2 einstein_global_light_changes_3
    kidnap_1 large_loop_1 mannequin_1 mannequin_3 mannequin_4 mannequin_5 mannequin_7
    mannequin_face_1 mannequin_face_2 mannequin_face_3 mannequin_head motion_1 planar_2 planar_3
    plant_1 plant_2 plant_3 plant_4 plant_5 plant_scene_1 plant_scene_2 plant_scene_3 reflective_1
    repetitive sfm_bench sfm_garden sfm_house_loop sfm_lab_room_1 sfm_lab_room_2
    sofa_1 sofa_2 sofa_3 sofa_4 sofa_shake table_3 table_4 table_7 vicon_light_1 vicon_light_2}"  # 61 [~6 GB]
# UZH-FPV: all Snapdragon sequences with ground truth.
UZHFPV_SEQS="${UZHFPV_SEQS:-
    indoor_forward_3_snapdragon_with_gt indoor_forward_5_snapdragon_with_gt
    indoor_forward_6_snapdragon_with_gt indoor_forward_7_snapdragon_with_gt
    indoor_forward_9_snapdragon_with_gt indoor_forward_10_snapdragon_with_gt
    indoor_45_2_snapdragon_with_gt indoor_45_4_snapdragon_with_gt indoor_45_9_snapdragon_with_gt
    indoor_45_12_snapdragon_with_gt indoor_45_13_snapdragon_with_gt indoor_45_14_snapdragon_with_gt
    outdoor_forward_1_snapdragon_with_gt outdoor_forward_3_snapdragon_with_gt
    outdoor_forward_5_snapdragon_with_gt outdoor_45_1_snapdragon_with_gt}"                   # 16 [11.9 GB]
# Bonn RGB-D Dynamic: all 26 sequences (incl. the 2 static references).
BONN_SEQS="${BONN_SEQS:-
    rgbd_bonn_balloon rgbd_bonn_balloon2 rgbd_bonn_balloon_tracking rgbd_bonn_balloon_tracking2
    rgbd_bonn_crowd rgbd_bonn_crowd2 rgbd_bonn_crowd3 rgbd_bonn_kidnapping_box rgbd_bonn_kidnapping_box2
    rgbd_bonn_moving_nonobstructing_box rgbd_bonn_moving_nonobstructing_box2
    rgbd_bonn_moving_obstructing_box rgbd_bonn_moving_obstructing_box2
    rgbd_bonn_person_tracking rgbd_bonn_person_tracking2
    rgbd_bonn_placing_nonobstructing_box rgbd_bonn_placing_nonobstructing_box2
    rgbd_bonn_placing_nonobstructing_box3 rgbd_bonn_placing_obstructing_box
    rgbd_bonn_removing_nonobstructing_box rgbd_bonn_removing_nonobstructing_box2
    rgbd_bonn_removing_obstructing_box rgbd_bonn_static rgbd_bonn_static_close_far
    rgbd_bonn_synchronous rgbd_bonn_synchronous2}"                                          # 26 [16.4 GB]
# LaMAria: the 21 training sequences with a dense pseudo-GT trajectory [~150 GB]: the 13 R_*
# benchmark sequences (easy/medium/hard/control points, 58 GB) and 8 long sequence_* recordings.
# Not included: sequence_5_11/5_12 (training, but only sparse control points, no GT trajectory)
# and the test split (63 sequences, ~900 GB, GT not public).
LAMARIA_SPLIT="${LAMARIA_SPLIT:-training}"
LAMARIA_SEQS="${LAMARIA_SEQS:-R_01_easy R_02_easy R_03_easy R_04_medium R_05_medium R_06_medium
    R_07_medium R_08_hard R_09_hard R_10_hard R_11_5cp R_12_10cp R_13_15cp
    sequence_1_19 sequence_1_20 sequence_2_11 sequence_2_12 sequence_3_17 sequence_3_18
    sequence_4_10 sequence_4_11}"

# ---------------------------------------------------------------- helpers
fetch() {  # fetch URL [FILENAME] -> prints path in $DL ; resumes partial downloads
    local url="$1" name="${2:-$(basename "${1%%\?*}")}"
    if [[ -s "$DL/$name" && ! -f "$DL/$name.part" ]]; then
        echo "$DL/$name"; return 0
    fi
    touch "$DL/$name.part"
    echo "[download] $url" >&2
    local ok=1
    if command -v curl >/dev/null 2>&1; then
        # many retries: the LaMAria server rate-limits (HTTP 429) during long downloads.
        # --retry covers 429/5xx/timeouts only, so a 404 still fails at once.
        curl -fL --retry 30 --retry-delay 30 --connect-timeout 30 -C - -o "$DL/$name" "$url" >&2 && ok=0
    else
        wget -c -q --show-progress --tries=30 --waitretry=30 -O "$DL/$name" "$url" >&2 && ok=0
    fi
    if [[ $ok == 0 && -s "$DL/$name" ]]; then
        rm -f "$DL/$name.part"; echo "$DL/$name"
    else
        echo "[download] FAILED $url" >&2; return 1
    fi
}

unzip_to() {  # unzip_to ZIP DEST_DIR ; python fallback when unzip is not installed
    if command -v unzip >/dev/null 2>&1; then unzip -q -o "$1" -d "$2"
    else python3 -m zipfile -e "$1" "$2"; fi
}

extract() {  # extract ARCHIVE DEST_DIR
    mkdir -p "$2"
    case "$1" in
        *.zip) unzip_to "$1" "$2" ;;
        *.tgz|*.tar.gz) tar -xzf "$1" -C "$2" ;;
        *.tar) tar -xf "$1" -C "$2" ;;
        *) echo "unknown archive $1" >&2; return 1 ;;
    esac || return 1
    [[ "$KEEP_ARCHIVES" == 0 ]] && rm -f "$1"
    return 0
}

done_marker() { [[ -f "$1/.downloaded" ]]; }
mark_done()   { touch "$1/.downloaded"; }
need()        { [[ -e "$1" ]] || { echo "[check] missing $1" >&2; return 1; }; }

# ---------------------------------------------------------------- EuRoC
# The old ASL server (robotics.ethz.ch/~asl-datasets) is offline. EuRoC now lives in the ETH
# Research Collection (doi:10.3929/ethz-b-000690084), one archive per room (machine_hall 12.7 GB,
# vicon_room1/2 6 GB each, including ROS bags), found through its DSpace REST API.
# Fallbacks: EUROC_BASE=<server with <room>/<seq>/<seq>.zip>, or copy <seq>/mav0 by hand.
euroc_room() { case "$1" in MH_*) echo machine_hall ;; V1_*) echo vicon_room1 ;; V2_*) echo vicon_room2 ;; esac; }

euroc_rc_url() {  # euroc_rc_url ROOM -> content URL of the Research Collection bitstream
    python3 - "$1" <<'PY'
import json, sys, urllib.request
api = "https://www.research-collection.ethz.ch/server/api"
get = lambda u: json.load(urllib.request.urlopen(u, timeout=60))
item = get(f"{api}/pid/find?id=20.500.11850/690084")
for b in get(item["_links"]["bundles"]["href"])["_embedded"]["bundles"]:
    if b["name"] != "ORIGINAL":
        continue
    for s in get(b["_links"]["bitstreams"]["href"] + "?size=200")["_embedded"]["bitstreams"]:
        print(s["name"], s["sizeBytes"], s["_links"]["content"]["href"], file=sys.stderr)
        if s["name"].startswith(sys.argv[1]):
            print(s["_links"]["content"]["href"]); sys.exit(0)
sys.exit(1)
PY
}

dl_euroc() {
    local s room
    for s in $EUROC_SEQS; do
        local dst="$RAW/euroc/$s"
        done_marker "$dst" && { echo "[euroc] $s present"; continue; }
        room=$(euroc_room "$s")
        local f=""
        if [[ -n "${EUROC_BASE:-}" ]]; then
            f=$(fetch "$EUROC_BASE/$room/$s/$s.zip") && extract "$f" "$dst"
        else
            # one archive per room: <room>.zip = <room>/<seq>/{<seq>.zip,<seq>.bag}, ...
            # Only <seq>.zip (ASL format) is taken out; the ROS bags are skipped.
            local url; url=$(euroc_rc_url "$room" 2>/dev/null) \
                || { echo "[euroc] no Research Collection archive for $room" >&2; FAILED+=("euroc/$s"); continue; }
            f=$(fetch "$url" "euroc_$room.zip") || { FAILED+=("euroc/$s"); continue; }
            local inner="$DL/euroc_$s.zip"
            if [[ ! -s "$inner" ]]; then
                python3 - "$f" "$s" "$inner" <<'PY' || { FAILED+=("euroc/$s"); continue; }
import shutil, sys, zipfile
room_zip, seq, out = sys.argv[1:]
with zipfile.ZipFile(room_zip) as z:
    member = next(n for n in z.namelist() if n.endswith(f"{seq}/{seq}.zip"))
    with z.open(member) as src, open(out + ".tmp", "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 24)
shutil.move(out + ".tmp", out)
PY
            fi
            extract "$inner" "$dst"
        fi
        need "$dst/mav0/cam0/data.csv" && mark_done "$dst" || FAILED+=("euroc/$s")
    done
    # room archives serve several sequences: delete them only at the end, and only if all went well
    if [[ "$KEEP_ARCHIVES" == 0 && ! " ${FAILED[*]-} " =~ " euroc/" ]]; then rm -f "$DL"/euroc_*.zip; fi
}

# ---------------------------------------------------------------- TUM RGB-D (freiburg1/2/3 from the name)
dl_tum() {
    local s fr
    for s in $TUM_SEQS; do
        local dst="$RAW/tum/$s"
        done_marker "$dst" && { echo "[tum] $s present"; continue; }
        fr=$(sed -E 's/.*(freiburg[0-9]).*/\1/' <<<"$s")
        local f; f=$(fetch "https://cvg.cit.tum.de/rgbd/dataset/$fr/$s.tgz") || { FAILED+=("tum/$s"); continue; }
        extract "$f" "$RAW/tum" && need "$dst/rgb.txt" && mark_done "$dst" || FAILED+=("tum/$s")  # tgz contains $s/
    done
}

# ---------------------------------------------------------------- Bonn RGB-D Dynamic
dl_bonn() {
    local s
    for s in $BONN_SEQS; do
        local dst="$RAW/bonn/$s"
        done_marker "$dst" && { echo "[bonn] $s present"; continue; }
        local f; f=$(fetch "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/$s.zip") || { FAILED+=("bonn/$s"); continue; }
        extract "$f" "$RAW/bonn" && need "$dst/rgb.txt" && mark_done "$dst" || FAILED+=("bonn/$s")  # zip contains $s/
    done
}

# ---------------------------------------------------------------- ETH3D SLAM (training, mono)
# <seq>_mono.zip: rgb/ (already undistorted), rgb.txt, calibration.txt (fx fy cx cy), groundtruth.txt
# Training list: https://www.eth3d.net/data/slam/dataset_list_training.txt
dl_eth3d() {
    local s
    for s in $ETH3D_SEQS; do
        local dst="$RAW/eth3d/$s"
        done_marker "$dst" && { echo "[eth3d] $s present"; continue; }
        local f; f=$(fetch "https://www.eth3d.net/data/slam/datasets/${s}_mono.zip") || { FAILED+=("eth3d/$s"); continue; }
        extract "$f" "$RAW/eth3d" && need "$dst/rgb.txt" && need "$dst/groundtruth.txt" \
            && mark_done "$dst" || FAILED+=("eth3d/$s")   # zip contains $s/ (VERIFY)
    done
}

# ---------------------------------------------------------------- UZH-FPV (Snapdragon, with GT)
dl_uzhfpv() {
    local base="${UZHFPV_BASE:-https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv-newer-versions/v3}"
    local cbase="${UZHFPV_CALIB_BASE:-https://download.ifi.uzh.ch/rpg/web/datasets/uzh-fpv/calib}"
    local s c calibs=()
    for s in $UZHFPV_SEQS; do
        local dst="$RAW/uzhfpv/$s"
        case "$s" in indoor_forward_*) calibs+=(indoor_forward_calib_snapdragon) ;;
                     indoor_45_*)      calibs+=(indoor_45_calib_snapdragon) ;;
                     outdoor_forward_*) calibs+=(outdoor_forward_calib_snapdragon) ;;
                     outdoor_45_*)     calibs+=(outdoor_45_calib_snapdragon) ;; esac
        done_marker "$dst" && { echo "[uzhfpv] $s present"; continue; }
        local f; f=$(fetch "$base/$s.zip") && extract "$f" "$dst" && mark_done "$dst" || FAILED+=("uzhfpv/$s")
    done
    for c in $(printf '%s\n' "${calibs[@]}" | sort -u); do
        local dst="$RAW/uzhfpv/$c"
        done_marker "$dst" && continue
        # zip contains $c/ itself -> extract into uzhfpv/ (config: ../<calib>/camchain-imucam-*.yaml)
        local f; f=$(fetch "$cbase/$c.zip") && extract "$f" "$RAW/uzhfpv" \
            && compgen -G "$dst/camchain-imucam-*.yaml" >/dev/null && mark_done "$dst" || FAILED+=("uzhfpv/$c")
    done
}

# ---------------------------------------------------------------- LaMAria (official server, ASL export)
# Same files as `python -m tools.download_lamaria --type asl` of github.com/cvg/lamaria:
#   asl_folder/<split>/<seq>.zip             images (aria/cam0, aria/cam1, aria/imu0)
#   pinhole_calibrations/<split>/<seq>.json  PINHOLE calibration of cam0/cam1
#   ground_truth/pseudo_dense/<seq>.txt      dense pseudo-GT (training only, not for all sequences)
#   ground_truth/sparse/<seq>.json           control points (only some sequences)
# Result: $RAW/lamaria/<seq>/{aria/, <seq>.json, <seq>.txt if pGT, <seq>_control_points.json if any}
dl_lamaria() {
    local base="${LAMARIA_BASE:-https://cvg-data.inf.ethz.ch/lamaria}" split="$LAMARIA_SPLIT"
    local s
    for s in $LAMARIA_SEQS; do
        local dst="$RAW/lamaria/$s"
        done_marker "$dst" && { echo "[lamaria] $s present"; continue; }
        local f j g c
        # training: the dense pseudo-GT trajectory is required (the benchmark needs GT).
        # Fetched first, so a sequence without GT costs no image download.
        g=""; c=""
        if [[ "$split" == training ]]; then
            g=$(fetch "$base/ground_truth/pseudo_dense/$s.txt" "lamaria_${s}_pGT.txt") \
                || { echo "[lamaria] $s: no dense pseudo-GT, skipped" >&2; FAILED+=("lamaria/$s(no GT)"); continue; }
            if curl -sfIL -o /dev/null -m 60 "$base/ground_truth/sparse/$s.json"; then
                c=$(fetch "$base/ground_truth/sparse/$s.json" "lamaria_${s}_cp.json") || c=""
            fi
        fi
        f=$(fetch "$base/asl_folder/$split/$s.zip") \
            && j=$(fetch "$base/pinhole_calibrations/$split/$s.json" "lamaria_$s.json") \
            || { FAILED+=("lamaria/$s"); continue; }
        extract "$f" "$dst" || { FAILED+=("lamaria/$s"); continue; }
        # zip may wrap everything in <seq>/: flatten
        if [[ -d "$dst/$s/aria" && ! -d "$dst/aria" ]]; then mv "$dst/$s"/* "$dst/" && rmdir "$dst/$s"; fi
        cp "$j" "$dst/$s.json"
        [[ -n "$g" ]] && cp "$g" "$dst/$s.txt"
        [[ -n "$c" ]] && cp "$c" "$dst/${s}_control_points.json"
        need "$dst/aria/cam0/data.csv" && mark_done "$dst" || FAILED+=("lamaria/$s")
    done
}

# ---------------------------------------------------------------- TartanAir (dropped; kept for completeness)
dl_tartanair() {
    local dst="$RAW/tartanair"
    done_marker "$dst" && return 0
    local f; f=$(fetch "${TARTANAIR_MONO_URL:-https://tartanair.blob.core.windows.net/tartanair-testing1/tartanair-test-mono-release.tar.gz}") \
        && extract "$f" "$dst" && mark_done "$dst" || FAILED+=("tartanair/images")
}

# ---------------------------------------------------------------- main
DATASETS=("$@")
[[ ${#DATASETS[@]} -eq 0 ]] && DATASETS=(euroc tum bonn eth3d uzhfpv lamaria)
for cmd in tar python3; do command -v $cmd >/dev/null || { echo "missing $cmd" >&2; exit 2; }; done
df -h "$DATA_ROOT" | tail -1 | awk '{print "[disk] " $4 " free on " $6}'

for d in "${DATASETS[@]}"; do
    declare -F "dl_$d" >/dev/null || { echo "unknown dataset $d" >&2; FAILED+=("$d"); continue; }
    echo "=== $d"
    "dl_$d"
done

echo "=== sizes"
du -sh "$RAW"/* 2>/dev/null
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "incomplete: ${FAILED[*]}" >&2
    exit 1
fi
echo "all requested sequences are under $RAW"
