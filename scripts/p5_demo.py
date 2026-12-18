# 데모 영상 만들기: 테스트 영상(학습에 안 쓴 본인 방 영상 6개)에 예측 결과 올리기
# 왼쪽 = 영상 + 스켈레톤, 오른쪽 = 정답 / 최종 모델 / 베이스라인 MLP 확률 막대
# 예측은 클립 단위 (클립 하나 = 동작 하나라서 클립 전체를 보고 한 번 판단)
# 각 클립은 1배속 -> 0.5배속 -> 0.5배속 순서로 재생
# 실행: python scripts/p5_demo.py  -> results/demo.mp4
import os, sys, subprocess
import cv2
import numpy as np
import torch
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_lopo import ROOT, ActionMLP, resample, windows, SEQ
from exp_test import load_test

W, H, VW = 1280, 720, 405           # 전체 크기, 왼쪽 영상 폭
FPS = 30
NAMES_KR = ["L을 가져가", "크림치즈허니", "크리스크로스"]
ORDER = ["me_L3", "me_honey2", "me_cc3", "me_L4", "me_honey3", "me_cc4"]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
GREEN, RED, GRAY = (40, 160, 70), (210, 50, 50), (120, 120, 120)


def font(sz):
    return ImageFont.truetype(FONT, sz, index=1)   # index 1 = KR


def clip_probs(path, test):
    ck = torch.load(os.path.join(ROOT, path))
    a = ck["args"]
    m = ActionMLP(); m.load_state_dict(ck["state_dict"]); m.eval()
    out = {}
    for it in test[a["preprocess"]]:
        w = [resample(it["seq"])] if a["resample"] else windows(it["seq"], a["stride"])
        with torch.no_grad():
            p = torch.softmax(m(torch.tensor(np.stack(w)).reshape(-1, SEQ, 99)), 1).mean(0).numpy()
        out[it["name"]] = p
    return out


def panel(label, p_final, p_base, speed):
    img = Image.new("RGB", (W - VW, H), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.text((40, 30), "정답", font=font(22), fill=GRAY)
    d.text((40, 58), NAMES_KR[label], font=font(44), fill=(20, 20, 20))
    for k, (title, p) in enumerate([("최종 모델", p_final), ("베이스라인 MLP", p_base)]):
        y0 = 160 + k * 260
        pred = int(np.argmax(p)); ok = pred == label
        d.text((40, y0), title, font=font(24), fill=GRAY)
        d.text((40, y0 + 32), f"{NAMES_KR[pred]}  {p[pred]*100:.0f}%", font=font(36), fill=(20, 20, 20))
        d.text((560, y0 + 36), "맞음" if ok else "틀림", font=font(32), fill=GREEN if ok else RED)
        for c in range(3):
            yy = y0 + 95 + c * 44
            d.text((40, yy), NAMES_KR[c], font=font(20), fill=(60, 60, 60))
            d.rectangle([200, yy + 4, 200 + 560, yy + 30], fill=(230, 230, 230))
            col = (GREEN if ok else RED) if c == pred else (170, 170, 170)
            d.rectangle([200, yy + 4, 200 + int(560 * p[c]), yy + 30], fill=col)
            d.text((775, yy), f"{p[c]*100:.0f}%", font=font(20), fill=(60, 60, 60))
    d.text((40, H - 50), f"재생 속도 {speed}x  ·  학습에 쓰지 않은 테스트 영상", font=font(18), fill=GRAY)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def card(lines):
    img = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(img)
    y = H // 2 - 40 * len(lines)
    for txt, sz in lines:
        w = d.textlength(txt, font=font(sz))
        d.text(((W - w) / 2, y), txt, font=font(sz), fill=(20, 20, 20)); y += sz + 30
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def video_frames(path):
    # 영상 읽으면서 화면용 2D 스켈레톤 그리기 (예측에는 안 씀, 보기용)
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    pose = mp.solutions.pose.Pose(model_complexity=1)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (VW, H), interpolation=cv2.INTER_AREA)
        r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if r.pose_landmarks:
            pts = [(int(l.x * VW), int(l.y * H)) for l in r.pose_landmarks.landmark]
            for a, b in mp.solutions.pose.POSE_CONNECTIONS:
                if a > 10 and b > 10:
                    cv2.line(f, pts[a], pts[b], (255, 255, 255), 4, cv2.LINE_AA)
                    cv2.line(f, pts[a], pts[b], (60, 180, 255), 2, cv2.LINE_AA)
        frames.append(f)
    pose.close()
    return frames


def main():
    test = {p: load_test(p) for p in ("none", "upright")}
    pf = clip_probs("models/final_mlp.pth", test)
    pb = clip_probs("models/baseline_mlp.pth", test)
    label = {it["name"]: it["label"] for it in test["none"]}
    vids = {os.path.splitext(f)[0]: os.path.join(ROOT, "data", "test_videos", c, f)
            for c in os.listdir(os.path.join(ROOT, "data", "test_videos"))
            for f in os.listdir(os.path.join(ROOT, "data", "test_videos", c))}
    out = os.path.join(ROOT, "results", "demo.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "20", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    write = lambda img, n=1: [ff.stdin.write(img.tobytes()) for _ in range(n)]
    write(card([("L을 가져가 챌린지 동작 분류", 44), ("클래스: L을 가져가 · 크림치즈허니 · 크리스크로스", 28)]), FPS * 4)
    for name in ORDER:
        frames = video_frames(vids[name])
        for speed, rep in [(1, 1), (0.5, 2), (0.5, 2)]:
            side = panel(label[name], pf[name], pb[name], speed)
            for f in frames:
                write(np.hstack([f, side]), rep)
        print(name, "final", np.round(pf[name], 2), "base", np.round(pb[name], 2))
    write(card([("끝", 44)]), FPS * 3)
    ff.stdin.close(); ff.wait()
    print("saved", out)


if __name__ == "__main__":
    main()
