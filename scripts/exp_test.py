# 최종 테스트: 학습 = A~D 12개 + 본인 복도 영상 5개 (클래스당 5~6개)
#            테스트 = 본인 방 영상 6개 (data/test_keypoints, 클래스당 2개)
# 테스트는 학습과 장소(방 vs 복도)·촬영 세션이 다름. 사람은 본인이 겹침 (보고서에 한계로 적음)
# 실행 예: python scripts/exp_test.py --name T1_baseline --save models/baseline_mlp.pth
#         python scripts/exp_test.py --name T4_final --resample --preprocess upright --mirror --save models/final_mlp.pth
import argparse, json, os, sys
import torch
from glob import glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_lopo import (CLASSES, OUT, ROOT, load_clips, resample, windows, mirror, augment, train_eval,
                      load_raw_with_info, align_upright, lowpass, fix_bone_length)


def load_test(preprocess):
    items = []
    for ci, cls in enumerate(CLASSES):
        for f in sorted(glob(os.path.join(ROOT, "data", "test_keypoints", cls, "*.npz"))):
            seq, frames, fps, total = load_raw_with_info(f)
            if preprocess in ("upright", "full"):
                seq, _ = align_upright(seq)
            if preprocess == "full":
                seq = fix_bone_length(lowpass(seq, fps))
            items.append({"name": os.path.basename(f)[:-4], "label": ci, "seq": seq.astype(np.float32)})
    return items


def run(args):
    clips = load_clips(args.preprocess, all_people=True)
    test = load_test(args.preprocess)
    for it in test:
        it["wins"] = [resample(it["seq"])] if args.resample else windows(it["seq"], args.stride)
    res = {"args": vars(args), "seeds": []}
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        trX, trY = [], []
        for c in clips:
            for s in [c["seq"]] + ([mirror(c["seq"])] if args.mirror else []):
                if args.resample:
                    trX.append(resample(s)); trY.append(c["label"])
                else:
                    for w in windows(s, args.stride):
                        trX.append(w); trY.append(c["label"])
                for _ in range(args.aug):
                    trX.append(augment(s, rng)); trY.append(c["label"])
        ps, model = train_eval(trX, trY, test, args, seed, return_model=True)
        if seed == 0 and args.save:      # 데모/p4용으로 seed 0 모델 저장
            os.makedirs(os.path.dirname(os.path.join(ROOT, args.save)), exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "args": vars(args)}, os.path.join(ROOT, args.save))
        preds = {it["name"]: {"label": it["label"], "pred": None if p is None else int(np.argmax(p)),
                              "prob": None if p is None else [round(float(v), 3) for v in p]}
                 for it, p in zip(test, ps)}
        res["seeds"].append({"seed": seed, "acc": float(np.mean([v["pred"] == v["label"] for v in preds.values()])),
                             "preds": preds})
    accs = [s["acc"] for s in res["seeds"]]
    res["mean"], res["std"] = float(np.mean(accs)), float(np.std(accs))
    cm = np.zeros((3, 4), int)
    for s in res["seeds"]:
        for v in s["preds"].values():
            cm[v["label"], 3 if v["pred"] is None else v["pred"]] += 1
    res["confusion"] = cm.tolist()
    json.dump(res, open(os.path.join(OUT, args.name + ".json"), "w"), indent=1, ensure_ascii=False)
    print(f"{args.name}: test acc {res['mean']*100:.1f} ± {res['std']*100:.1f}%  confusion {cm.tolist()}")
    # 클립별로 몇 번 맞았는지 (seed 5개 중)
    for n in res["seeds"][0]["preds"]:
        ok = sum(s["preds"][n]["pred"] == s["preds"][n]["label"] for s in res["seeds"])
        pr = np.mean([s["preds"][n]["prob"] for s in res["seeds"] if s["preds"][n]["prob"]], 0)
        print(f"   {n:10s} {ok}/{len(res['seeds'])}  mean prob L/cream/criss = {np.round(pr, 2)}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--preprocess", default="none", choices=["none", "upright", "full"])
    ap.add_argument("--resample", action="store_true")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--aug", type=int, default=0)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--model", default="mlp", choices=["mlp", "cnn"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--save", default="")
    run(ap.parse_args())
