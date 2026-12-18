import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
from scipy.signal import butter, filtfilt, medfilt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser, POSE_CONNECTIONS

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)

# ===== 내가 추가한 후처리 on/off =====
USE_UPRIGHT = True        # 1) 누워 있는 skeleton 세우기
USE_SPIKE_REMOVAL = False # 2) 튀는 값 제거 (해봤는데 이 영상에선 효과 없고 실제 동작만 깎아서 끔)
USE_LOWPASS = True        # 3) 떨림(jitter) 줄이기
USE_BONE_LENGTH = True    # 4) 뼈 길이 고정
CUTOFF_HZ = 6.0           # low-pass 차단 주파수 (cutoff 실험해서 고름)
VISUALIZE = False         # True로 하면 viser로 비교 재생


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


# =====================================================================
# 여기부터 내가 추가한 후처리
# =====================================================================

def load_raw_with_info(npz_path):
    """raw 좌표 + 프레임 번호 + fps 같이 불러오기"""
    f = np.load(npz_path, allow_pickle=True)
    df = pd.DataFrame(f["data"], columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames = np.sort(df["frame"].unique()).astype(int)
    seq = load_raw_keypoints(npz_path).astype(np.float64)
    fps = float(f["fps"]) if "fps" in f.files else 30.0
    total = int(f["total_frames"]) if "total_frames" in f.files else frames[-1] + 1
    return seq, frames, fps, total


# 0) 사람 못 잡은 프레임이 있으면 원래 코드에서는 그냥 빠져서 동작이 끊김 -> 앞뒤로 선형 보간
#    (이번 영상은 30프레임 다 잡혀서 실제로 채운 건 없음)
def fill_missing_frames(seq, frames, total):
    if len(frames) == total:
        return seq, 0
    full = np.zeros((total, 33, 3))
    t_all = np.arange(total)
    for j in range(33):
        for c in range(3):
            full[:, j, c] = np.interp(t_all, frames, seq[:, j, c])
    return full, total - len(frames)


# 1) skeleton 세우기
#    폰 영상은 회전 정보 때문에 MediaPipe가 누워 있는 사람을 볼 수 있음 -> skeleton이 옆으로 누워서 나옴
#    그러면 수업 코드의 높이 보정(y축)이 엉뚱한 방향에 적용됨
#    전체 프레임 평균 '골반->어깨' 방향이 +y(위쪽)가 되도록 전체를 회전시킴
def align_upright(seq):
    hip = (seq[:, 23] + seq[:, 24]) / 2
    sh = (seq[:, 11] + seq[:, 12]) / 2
    up = (sh - hip).mean(axis=0)
    up = up / np.linalg.norm(up)
    target = np.array([0.0, 1.0, 0.0])
    v = np.cross(up, target)
    s, c = np.linalg.norm(v), np.dot(up, target)
    if s < 1e-8:
        return seq.copy(), 0.0
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
    R = np.eye(3) + s * K + (1 - c) * K @ K          # 로드리게스 회전 공식
    angle = np.degrees(np.arccos(np.clip(c, -1, 1)))
    return seq @ R.T, angle


# 2) 한두 프레임만 관절이 엉뚱한 곳으로 튀는 값 제거
#    중앙값 필터랑 너무 차이 나는 값(MAD 기준)은 중앙값으로 바꿈
def remove_spikes(seq, win=5, k=4.0):
    out = seq.copy()
    n_fixed = 0
    for j in range(33):
        for c in range(3):
            x = seq[:, j, c]
            m = medfilt(x, win)
            r = x - m
            mad = np.median(np.abs(r - np.median(r))) + 1e-6
            bad = np.abs(r) > k * 1.4826 * mad + 0.02   # 2cm 이하 차이는 무시
            out[bad, j, c] = m[bad]
            n_fixed += int(bad.sum())
    return out, n_fixed


# 3) 떨림(jitter) 줄이기: Butterworth low-pass, filtfilt라서 시간 지연 없음
def lowpass(seq, fps, cutoff=CUTOFF_HZ, order=4):
    b, a = butter(order, cutoff / (fps / 2), btype="low")
    pad = min(3 * max(len(a), len(b)), seq.shape[0] - 1)
    return filtfilt(b, a, seq, axis=0, padlen=pad)


# 4) 뼈 길이가 프레임마다 달라지는 문제 -> 전체 프레임 중앙값 길이로 고정
#    골반에서 바깥쪽으로 내려가면서 방향은 그대로 두고 길이만 맞춤
BONE_TREE = [(23, 11), (24, 12), (11, 13), (13, 15), (12, 14), (14, 16),
             (23, 25), (25, 27), (27, 29), (29, 31), (24, 26), (26, 28), (28, 30), (30, 32)]
ATTACH = {15: [17, 19, 21], 16: [18, 20, 22]}   # 손가락 점은 손목 따라 같이 움직이기


def fix_bone_length(seq):
    out = seq.copy()
    lengths = {e: np.median(np.linalg.norm(seq[:, e[1]] - seq[:, e[0]], axis=1)) for e in BONE_TREE}
    for p, c in BONE_TREE:
        d = seq[:, c] - seq[:, p]
        d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
        new_c = out[:, p] + d * lengths[(p, c)]
        shift = new_c - out[:, c]
        out[:, c] = new_c
        for extra in ATTACH.get(c, []):
            out[:, extra] += shift
    # 얼굴 점(0~10)은 어깨 가운데 움직인 만큼 같이 이동
    mid_old = (seq[:, 11] + seq[:, 12]) / 2
    mid_new = (out[:, 11] + out[:, 12]) / 2
    out[:, 0:11] += (mid_new - mid_old)[:, None]
    return out


def refine(raw_seq, frames, fps, total):
    seq, info = raw_seq.copy(), {}
    seq, info["filled_frames"] = fill_missing_frames(seq, frames, total)
    if USE_UPRIGHT:
        seq, info["upright_rot_deg"] = align_upright(seq)
    if USE_SPIKE_REMOVAL:
        seq, info["spikes"] = remove_spikes(seq)
    if USE_LOWPASS:
        seq = lowpass(seq, fps)
    if USE_BONE_LENGTH:
        seq = fix_bone_length(seq)
    seq = create_height_corrected_target(seq)   # 마지막에 수업 높이 보정 그대로 적용
    return seq, info


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

        # ---------------------------------------
        # 3) [추가] 내 후처리 적용
        # ---------------------------------------
        raw_seq, frames, fps, total = load_raw_with_info(path)
        refined_seq, info = refine(raw_seq, frames, fps, total)
        np.save(os.path.join(OUT_DIR, f"{base}_refined.npy"), refined_seq)
        export_unity_csv(refined_seq, os.path.join(OUT_DIR, f"{base}_refined.csv"))
        print(f"Saved refined → {base}_refined.npy  ({info})")

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    if VISUALIZE:
        vis = PoseViser(fps=30)
        target = np.load(f"./data/processed/{base}_target.npy", allow_pickle=True).astype(float)
        refined = np.load(f"./data/processed/{base}_refined.npy")
        T = min(len(target), len(refined))
        vis.play_two_sequences(target[:T], refined[:T])   # 왼쪽: 수업 후처리, 오른쪽: 내 후처리


if __name__ == "__main__":
    main()
