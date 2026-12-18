# L을 가져가 챌린지 동작 분류 (AI와 머신러닝 기말 프로젝트)

MediaPipe 3D 키포인트로 챌린지 안무 3개(**L을 가져가 / 크림치즈허니 / 크리스크로스**)를 분류함.
영상은 올리지 않았고 추출한 키포인트(`data/raw_keypoints`, `data/test_keypoints`)와 학습된 모델(`models/`)만 있음.

## 1. 설치 (Python 3.11)

```bash
pip install -r requirements.txt
```

- 처음 실행할 때 MediaPipe가 heavy 포즈 모델(`pose_landmark_heavy.tflite`)을 자동으로 받음.
  인터넷이 막혀 있으면 이 파일을 `site-packages/mediapipe/modules/pose_landmark/`에 직접 넣어야 함.
- 키포인트가 이미 레포에 있어서 **2번부터는 영상 없이 바로 재현 가능**.

## 2. 데이터

GitHub: https://github.com/gayounglee-0417/gayounglee_finalproject

공개 영상 출처 (유튜브 쇼츠, 동작 구간만 잘라서 사용):
- https://youtube.com/shorts/hoVJeMcSeto
- https://youtube.com/shorts/8QmJoyq8WQY
- https://youtube.com/shorts/RjA9OxfG5nI
- https://youtube.com/shorts/FQKf-ge5eZU

| 구분 | 폴더 | 내용 | 클래스당 |
|---|---|---|---|
| 학습 | `data/raw_keypoints/<클래스>/` | 공개 영상 4명(A~D) + 본인 복도 촬영 | L 6, 크림치즈 5, 크리스크로스 6 |
| 테스트 | `data/test_keypoints/<클래스>/` | 본인 방 촬영 (학습에 안 씀) | 2 |

영상에서 키포인트를 다시 뽑으려면 영상을 `data/raw_videos/<클래스>/`, `data/test_videos/<클래스>/`에 넣고:

```bash
python scripts/p1_create_raw_keypoints.py
```

## 3. 학습 / 실험 (재실행 순서)

```bash
# (1) 사람 단위 교차검증 (A~D 중 1명씩 빼고 평가, seed 5개) -> 실험 표 E1~E5
python scripts/exp_lopo.py --name E1_lopo_baseline
python scripts/exp_lopo.py --name E2_resample --resample
python scripts/exp_lopo.py --name E3_upright  --resample --preprocess upright
python scripts/exp_lopo.py --name E4_mirror   --resample --preprocess upright --mirror
python scripts/exp_lopo.py --name E5_cnn      --resample --preprocess upright --mirror --model cnn

# (2) 최종 학습 + 테스트셋 평가, 모델 저장 -> models/*.pth
python scripts/exp_test.py --name T1_baseline --save models/baseline_mlp.pth
python scripts/exp_test.py --name T4_final --resample --preprocess upright --mirror --save models/final_mlp.pth
```

결과는 `results/experiments/<이름>.json`에 저장됨 (정확도 평균±표준편차, 혼동 행렬, 클립별 확률).

수업 베이스라인 파이프라인(p1_2 → p2 → p3 → p4)도 `scripts/`에 그대로 있음.

## 4. 데모 실행

```bash
python scripts/p5_demo.py     # data/test_videos 필요 -> results/demo.mp4
```

테스트 영상 위에 정답, 최종 모델, 베이스라인 MLP의 예측과 확률을 표시함 (클립 단위 예측).

## 5. 결과 요약

최종 모델 = 수업 베이스라인 MLP (2970→128→64→3) + 30프레임 리샘플 + 몸 세우기(upright) + 좌우반전 증강

| 실험 | 바꾼 것 | 교차검증 (A~D, 12클립) | 테스트 (본인 방, 6클립) |
|---|---|---|---|
| E1 | 베이스라인 MLP | 66.7% | 66.7% |
| E2 | + 30프레임 리샘플 | 75.0% | 63.3% |
| E3 | + 몸 세우기 | 83.3% | 66.7% |
| **E4 (최종)** | **+ 좌우반전 증강** | **95.0 ± 4.1%** | **100%** |
| E5 | 1D-CNN으로 교체 | 95.0 ± 4.1% | 100% |

- 테스트에서 베이스라인은 오른손으로 L을 한 영상 2개를 모두 크림치즈허니로 틀림 → 좌우반전 증강으로 해결
- 교차검증에서 남은 오답: B의 크리스크로스 → L (5번 중 3번). 동작을 작게 하는 사람이라 L 자세와 비슷함
- E4와 E5 성능이 같아서 더 단순한 MLP를 최종으로 고름
