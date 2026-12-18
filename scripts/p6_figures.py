# 보고서용 그림: 실험별 정확도, 테스트 혼동 행렬, 손목 높이(어느 팔로 L을 하는지)
# 실행: python scripts/p6_figures.py -> results/figures/*.png
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_lopo import ROOT, OUT
from p1_2_post_processing import load_raw_with_info, align_upright

for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:   # 한글 폰트 (없으면 기본 폰트)
    if os.path.exists(p):
        fm.fontManager.addfont(p); plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)
NAMES = ["L을 가져가", "크림치즈허니", "크리스크로스"]
J = lambda n: json.load(open(os.path.join(OUT, n + ".json")))

# 1) 실험별 정확도 (교차검증 vs 테스트)
exps = [("E1", "베이스라인"), ("E2", "+리샘플"), ("E3", "+몸 세우기"), ("E4", "+좌우반전\n(최종)"), ("E5", "1D-CNN")]
lopo = [J(n)["mean"] * 100 for n in ["E1_lopo_baseline", "E2_resample", "E3_upright", "E4_mirror", "E5_cnn"]]
lstd = [J(n)["std"] * 100 for n in ["E1_lopo_baseline", "E2_resample", "E3_upright", "E4_mirror", "E5_cnn"]]
test = [J(n)["mean"] * 100 for n in ["T1_baseline", "T2_resample", "T3_upright", "T4_final", "T5_cnn"]]
x = np.arange(5)
fig, ax = plt.subplots(figsize=(9, 4.2))
b1 = ax.bar(x - 0.2, lopo, 0.38, yerr=lstd, capsize=3, color="#7aa6d6", label="교차검증 (A~D, 12클립)")
b2 = ax.bar(x + 0.2, test, 0.38, color="#1f5fa8", label="테스트 (본인 방 영상, 6클립)")
for bars, err in ((b1, lstd), (b2, [0] * 5)):
    for r, e in zip(bars, err):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + e + 1.5, f"{r.get_height():.1f}", ha="center", fontsize=9)
ax.set_xticks(x, [f"{a}\n{b}" for a, b in exps]); ax.set_ylim(0, 118); ax.set_xlim(-0.6, 4.6); ax.set_ylabel("클립 정확도 (%)")
ax.axhline(33.3, color="gray", ls=":", lw=1); ax.text(-0.55, 35, "찍기 33%", fontsize=8, color="gray")
ax.legend(loc="upper left", fontsize=9, frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "acc_by_experiment.png"), dpi=200); plt.close()

# 2) 테스트 혼동 행렬 (베이스라인 vs 최종, seed 5개 합침)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, (n, t) in zip(axs, [("T1_baseline", "베이스라인 MLP (E1)"), ("T4_final", "최종 모델 (E4)")]):
    cm = np.array(J(n)["confusion"])[:, :3]
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=10)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > 5 else "black", fontsize=12)
    ax.set_xticks(range(3), NAMES, fontsize=9); ax.set_yticks(range(3), NAMES, fontsize=9)
    ax.set_xlabel("예측"); ax.set_ylabel("정답"); ax.set_title(f"{t}\n테스트 6클립 × seed 5 = 30번", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "confusion_test.png"), dpi=200); plt.close()

# 3) L 동작에서 어느 손목을 드는지 (몸 세운 뒤, 어깨 중앙 대비 손목 최고 높이)
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "data", "*keypoints", "L", "*.npz"))):
    s, _ = align_upright(load_raw_with_info(f)[0])
    mid = (s[:, 11, 1] + s[:, 12, 1]) / 2
    rows.append((os.path.basename(f)[:-4], "test" in f, (s[:, 15, 1] - mid).max(), (s[:, 16, 1] - mid).max()))
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(rows))
ax.bar(x - 0.2, [r[2] for r in rows], 0.38, color="#e08a3c", label="왼손목")
ax.bar(x + 0.2, [r[3] for r in rows], 0.38, color="#3c7ee0", label="오른손목")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x, [r[0] + ("\n(테스트)" if r[1] else "") for r in rows], fontsize=9)
ax.set_ylabel("어깨 중앙 대비 최고 높이 (m)")
ax.set_title("L을 가져가: 어느 팔로 L을 만드는가 (0보다 크면 어깨 위로 올림)", fontsize=10)
ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "wrist_height_L.png"), dpi=200); plt.close()
for r in rows:
    print(r[0], round(float(r[2]), 2), round(float(r[3]), 2))
print("saved figures ->", FIG)
