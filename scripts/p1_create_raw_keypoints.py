# scripts/download_and_extract.py

import os
import sys
from glob import glob
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")        # 본인 촬영 테스트 영상 (방)
TEST_KEYPOINT_DIR = os.path.join(ROOT, "data", "test_keypoints")

# 복도에서 찍은 본인 영상은 사람이 멀리 작게 나와서 검출 0프레임 -> 사람 있는 부분만 크롭 (화면 비율)
CROP = {n: (0.25, 0.18, 0.80, 0.62) for n in ["me_L1", "me_L2", "me_honey1", "me_cc1", "me_cc2"]}
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose

APPLY_ROTATION = True   # False로 하면 원래 코드처럼 회전 적용 안 함 (비교용 L_pose_norotate.npz 만들 때 씀)

# [수정] 원래는 Pose 모델 하나를 모든 영상에서 같이 써서 앞 영상의 tracking 상태가 다음 영상으로 넘어갔음
# -> 영상마다 새로 만들도록 함수로 바꿈
def make_pose_model():
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

def download_youtube(url):
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data", crop=None):
    cap = cv2.VideoCapture(video_path)
    # [수정] 폰으로 편집한 세로 영상은 '회전 정보'만 붙어 있고 실제 프레임은 가로로 누워 있음
    # OpenCV가 이걸 자동으로 안 돌려줘서 MediaPipe가 누워 있는 사람을 보고 있었음 -> 회전 적용
    if APPLY_ROTATION:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)   # [추가] 후처리(필터)할 때 필요해서 같이 저장
    pose_model = make_pose_model()
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # [추가] 사람이 멀리 작게 찍힌 영상은 검출이 0프레임이라 사람 주변만 잘라서 넣음
        # crop = (x0, y0, x1, y1) 화면 비율. world landmark는 골반 기준 미터 단위라 잘라도 크기 그대로
        if crop is not None:
            h, w = frame.shape[:2]
            frame = frame[int(crop[1] * h):int(crop[3] * h), int(crop[0] * w):int(crop[2] * w)]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    # data 형식은 원래랑 똑같이 두고 fps, 전체 프레임 수만 추가로 저장 (p2~p4 코드는 그대로 동작함)
    np.savez(out_path, data=df.to_numpy(), fps=fps, total_frames=frame_idx)
    pose_model.close()
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
    # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
    #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
    #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
    # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
    #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
    #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
    # 이번 과제는 링크 대신 mp4로 함: 쇼츠 한 영상에 여러 동작이 섞여 있어서
    # 'L을 가져가' 동작 부분만 직접 잘라 mp4로 만들고 data/raw_videos에 넣음
    url_list = []

    for url in url_list:
        video_path, name = download_youtube(url)
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        # Optional : Diverse Types of Data

    # [추가] data/raw_videos 폴더에 있는 mp4 전부 추출
    if not url_list:
        # [최종 프로젝트] data/raw_videos/<클래스>/*.mp4 -> data/raw_keypoints/<클래스>/*.npz
        # (p2_create_dataset.py가 폴더 이름을 라벨로 씀)
        # 학습용 raw_videos -> raw_keypoints, 테스트용 test_videos -> test_keypoints (폴더를 아예 나눔)
        for vid_dir, kp_dir in [(RAW_VIDEO_DIR, RAW_KEYPOINT_DIR), (TEST_VIDEO_DIR, TEST_KEYPOINT_DIR)]:
            for cls in sorted(os.listdir(vid_dir)):
                cls_dir = os.path.join(vid_dir, cls)
                if not os.path.isdir(cls_dir):
                    continue
                out_dir = os.path.join(kp_dir, cls)
                os.makedirs(out_dir, exist_ok=True)
                for video_path in sorted(glob(f"{cls_dir}/*.mp4")):
                    name = os.path.splitext(os.path.basename(video_path))[0]
                    if not APPLY_ROTATION:
                        name += "_norotate"
                    print(f"🎬 {cls}/{name}")
                    extract_3d_keypoints(video_path, out_dir, name, CROP.get(name))

if __name__ == "__main__":
    main()
