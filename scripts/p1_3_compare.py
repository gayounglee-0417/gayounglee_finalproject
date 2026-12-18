# 후처리 전/후 비교: 수치 + 그래프 + 비교 영상
# 실행: python scripts/p1_3_compare.py  (p1, p1_2 먼저 실행해야 함)
import os, sys, json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from utils.viser_test import POSE_CONNECTIONS
from p1_2_post_processing import (load_raw_with_info, create_height_corrected_target, align_upright,
                                  lowpass, refine, BONE_TREE)

PROC = os.path.join(ROOT, "data", "processed")
FIG = os.path.join(ROOT, "data", "figures")
os.makedirs(FIG, exist_ok=True)
BODY = list(range(11, 33))   # 얼굴 빼고 몸 관절만 평가

NAME = "L_pose"                 # 회전 적용해서 뽑은 데이터
NAME_NOROT = "L_pose_norotate"  # 원래 p1 코드처럼 회전 적용 안 하고 뽑은 데이터


def tilt(seq):
    # 몸통(골반->어깨)이 위쪽(+y)에서 몇 도 기울었는지
    v = ((seq[:, 11] + seq[:, 12]) / 2 - (seq[:, 23] + seq[:, 24]) / 2).mean(0)
    return float(np.degrees(np.arccos(v[1] / np.linalg.norm(v))))


def jitter(seq, fps):
    # 떨림: 가속도 크기 평균 (m/s^2), 작을수록 부드러움
    return float(np.linalg.norm(np.diff(seq[:, BODY], 2, axis=0) * fps ** 2, axis=2).mean())


def bone_cv(seq, bones=BONE_TREE):
    # 뼈 길이 변동(%) = 표준편차/평균
    return float(np.mean([np.linalg.norm(seq[:, c] - seq[:, p], axis=1).std() /
                          np.linalg.norm(seq[:, c] - seq[:, p], axis=1).mean() * 100 for p, c in bones]))


def shape_diff(a, b):
    # 바라보는 방향(y축 회전)만 다를 수 있어서 제일 잘 맞는 각도로 돌린 뒤 관절 거리 평균(cm)
    best = 1e9
    for deg in range(-180, 180):
        r = np.radians(deg)
        R = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
        best = min(best, np.linalg.norm(a @ R.T - b, axis=2)[:, BODY].mean() * 100)
    return float(best)


def hip_h(seq):
    return (seq[:, 23, 1] + seq[:, 24, 1]) / 2


def main():
    raw, frames, fps, total = load_raw_with_info(os.path.join(ROOT, "data", "raw_keypoints", NAME + ".npz"))
    raw_nr, _, _, _ = load_raw_with_info(os.path.join(ROOT, "data", "raw_keypoints", NAME_NOROT + ".npz"))
    tgt, tgt_nr = create_height_corrected_target(raw), create_height_corrected_target(raw_nr)
    ref, _ = refine(raw, frames, fps, total)
    ref_nr, _ = refine(raw_nr, frames, fps, total)
    up, _ = align_upright(raw)   # 세우기만 한 것 (떨림/뼈길이 비교 기준)

    m = {
        "frames": total, "fps": round(fps, 2),
        "tilt_deg": {"norotate_raw": tilt(raw_nr), "rotate_raw": tilt(raw), "refined": tilt(ref)},
        "hip_height_mean_cm": {"norotate_provided": hip_h(tgt_nr).mean() * 100, "rotate_provided": hip_h(tgt).mean() * 100,
                               "norotate_refined": hip_h(ref_nr).mean() * 100, "rotate_refined": hip_h(ref).mean() * 100},
        "head_height_mean_cm": {"norotate_provided": tgt_nr[:, 0, 1].mean() * 100, "rotate_refined": ref[:, 0, 1].mean() * 100},
        "hip_height_range_cm": {"norotate_provided": np.ptp(hip_h(tgt_nr)) * 100, "rotate_provided": np.ptp(hip_h(tgt)) * 100,
                                "rotate_refined": np.ptp(hip_h(ref)) * 100},
        "norotate_vs_rotate_after_upright_cm": shape_diff(ref_nr, ref),
        "jitter": {"raw": jitter(raw, fps), "refined": jitter(ref, fps)},
        "bone_cv_pct": {"raw": bone_cv(raw), "refined": bone_cv(ref)},
        "bone_cv_L_upperarm_pct": {"raw": bone_cv(raw, [(11, 13)]), "refined": bone_cv(ref, [(11, 13)])},
        "avg_change_cm": float(np.linalg.norm(ref - create_height_corrected_target(up), axis=2)[:, BODY].mean() * 100),
    }

    # cutoff 실험: 차단 주파수별로 떨림 감소 vs 원래 동작이 얼마나 바뀌는지
    sweep = []
    for fc in [3, 4, 5, 6, 8, 10, 12]:
        f = lowpass(up, fps, fc)
        sweep.append({"fc": fc, "jitter_down_pct": (1 - jitter(f, fps) / jitter(up, fps)) * 100,
                      "rms_change_cm": float(np.sqrt(((f - up)[:, BODY] ** 2).sum(2).mean()) * 100),
                      "kick_kept_pct": float(np.ptp(f[:, 31, 0]) / np.ptp(up[:, 31, 0]) * 100)})
    m["cutoff_sweep"] = sweep
    json.dump(m, open(os.path.join(FIG, "metrics.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(m, indent=2, ensure_ascii=False))

    t = np.arange(total) / fps

    # 그림 1: cutoff 실험
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    x = [s["rms_change_cm"] for s in sweep]; y = [s["jitter_down_pct"] for s in sweep]
    ax.plot(x, y, "o-")
    for s in sweep:
        ax.annotate(f'{s["fc"]}Hz', (s["rms_change_cm"], s["jitter_down_pct"]), textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax.set_xlabel("avg change from raw (cm)"); ax.set_ylabel("jitter reduction (%)"); ax.set_title("Low-pass cutoff")
    ax.grid(True)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "cutoff.png"), dpi=200); plt.close()

    # 그림 2: 떨림이 제일 큰 깊이(z) 방향 궤적 - low-pass 효과만 따로 보기
    lp = lowpass(up, fps)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for a, (j, name) in zip(ax, [(15, "Left wrist z (depth)"), (32, "Right toe z (depth)")]):
        a.plot(t, up[:, j, 2] * 100, "o-", ms=3, label="raw")
        a.plot(t, lp[:, j, 2] * 100, label="low-pass 6Hz")
        a.set_title(name); a.set_xlabel("time (s)"); a.set_ylabel("cm"); a.legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "traj.png"), dpi=200); plt.close()

    # 그림 3: 뼈 길이
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for (p, c), name in [((11, 13), "L upper arm"), ((29, 31), "L foot")]:
        l, = ax.plot(t, np.linalg.norm(raw[:, c] - raw[:, p], axis=1) * 100, "o-", ms=3, label=f"{name} raw")
        ax.plot(t, np.linalg.norm(ref[:, c] - ref[:, p], axis=1) * 100, "--", color=l.get_color(), label=f"{name} refined")
    ax.set_xlabel("time (s)"); ax.set_ylabel("bone length (cm)"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "bone.png"), dpi=200); plt.close()

    make_video(os.path.join(ROOT, "data", "raw_videos", NAME + ".mp4"), tgt_nr, ref, fps)


def draw_front(pts, size, color, title):
    W, H = size
    img = np.full((H, W, 3), 255, np.uint8)
    s = H / 2.3
    P = lambda p: (int(W / 2 + p[0] * s), int(H - 40 - p[1] * s))
    cv2.line(img, (0, H - 40), (W, H - 40), (170, 170, 170), 2)
    for a, b in POSE_CONNECTIONS:
        cv2.line(img, P(pts[a]), P(pts[b]), color, 4, cv2.LINE_AA)
    for j in range(11, 33):
        cv2.circle(img, P(pts[j]), 5, (60, 60, 60), -1, cv2.LINE_AA)
    cv2.putText(img, title, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return img


# 비교 영상: 원본 | 수업 코드 그대로 (회전 X + 높이 보정) | 내 후처리
def make_video(video_path, provided, refined, fps, slow=3):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    tmp = os.path.join(FIG, "compare_tmp.mp4"); out = None; t = 0
    while True:
        ok, fr = cap.read()
        if not ok or t >= len(refined):
            break
        H = 600
        fr = cv2.resize(fr, (int(fr.shape[1] * H / fr.shape[0]), H))
        a = draw_front(provided[t], (420, H), (0, 120, 255), "provided")
        b = draw_front(refined[t], (420, H), (40, 160, 40), "refined")
        frame = np.hstack([fr, a, b])
        if out is None:
            out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps / slow, (frame.shape[1], frame.shape[0]))
        out.write(frame); t += 1
    cap.release(); out.release()
    dst = os.path.join(FIG, "compare.mp4")
    os.system(f'ffmpeg -y -loglevel error -i "{tmp}" -c:v libx264 -preset veryfast -pix_fmt yuv420p "{dst}"')
    os.remove(tmp)
    print("video →", dst, f"({slow}배 느리게)")


if __name__ == "__main__":
    main()
