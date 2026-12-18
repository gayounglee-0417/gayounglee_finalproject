# 실험용: 사람 단위 교차검증 (leave-one-person-out, LOPO)
# 사람 4명(A~D) 중 1명을 테스트로 빼고 나머지 3명으로 학습 -> 4번 돌려서 12개 클립 전부 평가
# 같은 설정을 seed 5개로 반복해서 평균 ± 표준편차로 비교함
#
# 실행 예: python scripts/exp_lopo.py --name E1_lopo_baseline
#         python scripts/exp_lopo.py --name E2_resample --resample
#         python scripts/exp_lopo.py --name E3_upright --resample --preprocess upright
import argparse, json, os, sys
from glob import glob
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from p1_2_post_processing import load_raw_with_info, align_upright, lowpass, fix_bone_length

CLASSES = ["L", "creamcheese", "crisscross"]
PERSONS = ["A", "B", "C", "D"]
SEQ = 30
OUT = os.path.join(ROOT, "results", "experiments")
os.makedirs(OUT, exist_ok=True)

# 왼쪽/오른쪽 관절 번호 짝 (좌우 반전할 때 바꿔줌)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
            (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
FLIP_IDX = np.arange(33)
for a, b in LR_PAIRS:
    FLIP_IDX[a], FLIP_IDX[b] = b, a


# ---------------- 데이터 ----------------
def load_clips(preprocess, all_people=False):
    clips = []
    for ci, cls in enumerate(CLASSES):
        for f in sorted(glob(os.path.join(ROOT, "data", "raw_keypoints", cls, "*.npz"))):
            person = os.path.basename(f)[0]
            if not all_people and person not in PERSONS:   # LOPO 표(E1~E5)는 A~D 4명만으로 계산
                continue
            seq, frames, fps, total = load_raw_with_info(f)
            if preprocess in ("upright", "full"):  # Assignment 3 후처리 재사용
                seq, _ = align_upright(seq)        # 몸 세우기 (카메라 기울기 보정)
            if preprocess == "full":
                seq = lowpass(seq, fps)            # 6Hz 떨림 제거
                seq = fix_bone_length(seq)         # 뼈 길이 고정
            clips.append({"person": person, "label": ci, "seq": seq.astype(np.float32), "fps": fps,
                          "name": os.path.basename(f)[:-4]})
    return clips


def resample(seq, T=SEQ):
    # 클립 전체를 T프레임으로 늘리거나 줄임 (선형 보간) -> fps, 길이 달라도 같은 모양
    t_old = np.linspace(0, 1, len(seq))
    t_new = np.linspace(0, 1, T)
    flat = seq.reshape(len(seq), -1)
    out = np.stack([np.interp(t_new, t_old, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape(T, 33, 3).astype(np.float32)


def windows(seq, stride=15):
    # 수업 p2 방식: 30프레임 창을 stride씩 밀면서 자르기 (30프레임보다 짧으면 0개)
    return [seq[s:s + SEQ] for s in range(0, len(seq) - SEQ + 1, stride)]


def mirror(seq):
    # 좌우 반전: x 부호 뒤집고 왼쪽/오른쪽 관절 번호 바꾸기
    out = seq[:, FLIP_IDX].copy()
    out[..., 0] *= -1
    return out


def augment(seq, rng):
    # 학습용 변형: 속도(0.8~1.2배), 시작 위치, y축 회전 ±15도, 크기 ±10%, 작은 노이즈
    T = len(seq)
    L = int(np.clip(T * rng.uniform(0.8, 1.0), 10, T))
    st = rng.integers(0, T - L + 1)
    s = resample(seq[st:st + L])
    a = np.radians(rng.uniform(-15, 15))
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], np.float32)
    s = s @ R.T * rng.uniform(0.9, 1.1)
    return (s + rng.normal(0, 0.005, s.shape)).astype(np.float32)


# ---------------- 모델 ----------------
class ActionMLP(nn.Module):           # 수업 baseline 그대로
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(input_size, 128), nn.ReLU(),
                                     nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.network(x)


class TemporalCNN(nn.Module):          # 시간 순서를 보는 1D CNN (프레임 축으로 conv)
    def __init__(self, num_classes=3, ch=64, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(99, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(ch, num_classes))

    def forward(self, x):              # x: (B, 30, 99) -> (B, 99, 30)
        return self.net(x.transpose(1, 2))


def train_eval(train_X, train_y, test_items, args, seed, return_model=False):
    torch.manual_seed(seed)
    model = (TemporalCNN() if args.model == "cnn" else ActionMLP())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    X = torch.tensor(np.stack(train_X).reshape(len(train_X), SEQ, 99))
    y = torch.tensor(train_y)
    g = torch.Generator().manual_seed(seed)
    for ep in range(args.epochs):      # 검증셋으로 best epoch 고르지 않고 epoch 고정
        model.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 16):
            idx = perm[i:i + 16]
            if len(idx) < 2 and args.model == "cnn":
                continue
            opt.zero_grad()
            loss = lossf(model(X[idx]), y[idx])
            loss.backward(); opt.step()
    model.eval()
    out = []
    with torch.no_grad():
        for it in test_items:          # 클립 하나 = 창 여러 개면 확률 평균
            if len(it["wins"]) == 0:
                out.append(None); continue
            xb = torch.tensor(np.stack(it["wins"]).reshape(-1, SEQ, 99))
            p = torch.softmax(model(xb), 1).mean(0).numpy()
            out.append(p)
    return (out, model) if return_model else out


def run(args):
    clips = load_clips(args.preprocess)
    rng_master = np.random.default_rng(0)
    res = {"args": vars(args), "seeds": []}
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        preds = {}
        for test_p in PERSONS:
            trX, trY = [], []
            for c in clips:
                if c["person"] == test_p:
                    continue
                srcs = [c["seq"]] + ([mirror(c["seq"])] if args.mirror else [])
                for s in srcs:
                    if args.resample:
                        trX.append(resample(s)); trY.append(c["label"])
                    else:
                        for w in windows(s, args.stride):
                            trX.append(w); trY.append(c["label"])
                    for _ in range(args.aug):
                        trX.append(augment(s, rng)); trY.append(c["label"])
            test_items = []
            for c in clips:
                if c["person"] != test_p:
                    continue
                w = [resample(c["seq"])] if args.resample else windows(c["seq"], args.stride)
                test_items.append({"name": c["name"], "label": c["label"], "wins": w})
            ps = train_eval(trX, trY, test_items, args, seed)
            for it, p in zip(test_items, ps):
                preds[it["name"]] = {"label": it["label"],
                                     "pred": None if p is None else int(np.argmax(p)),
                                     "prob": None if p is None else [round(float(v), 3) for v in p],
                                     "n_train": len(trX)}
        acc = np.mean([v["pred"] == v["label"] for v in preds.values()])
        res["seeds"].append({"seed": seed, "acc": float(acc), "preds": preds})
    accs = [s["acc"] for s in res["seeds"]]
    res["mean"], res["std"] = float(np.mean(accs)), float(np.std(accs))
    # 혼동 행렬 (seed 전부 합침, 예측 불가는 따로 셈)
    cm = np.zeros((3, 4), int)
    for s in res["seeds"]:
        for v in s["preds"].values():
            cm[v["label"], 3 if v["pred"] is None else v["pred"]] += 1
    res["confusion"] = cm.tolist()
    per_person = {p: float(np.mean([v["pred"] == v["label"] for s in res["seeds"]
                                    for k, v in s["preds"].items() if k[0] == p])) for p in PERSONS}
    res["per_person"] = per_person
    json.dump(res, open(os.path.join(OUT, args.name + ".json"), "w"), indent=1, ensure_ascii=False)
    print(f"{args.name}: clip acc {res['mean']*100:.1f} ± {res['std']*100:.1f}%  per person {per_person}")
    print("  confusion (rows=true L/cream/criss, cols=pred L/cream/criss/none):", cm.tolist())
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--preprocess", default="none", choices=["none", "upright", "full"])
    ap.add_argument("--resample", action="store_true")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--aug", type=int, default=0)        # 클립당 augmentation 개수
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--model", default="mlp", choices=["mlp", "cnn"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    run(ap.parse_args())
