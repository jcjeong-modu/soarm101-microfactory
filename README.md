# 양팔 SO-ARM101로 시험관 하나 옮기기

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jcjeong-modu/soarm101-microfactory/blob/main/SO101_One_Tube_Colab.ipynb)

MuJoCo 시뮬레이션에서 왼손이 누운 시험관을 들어 오른손에 건네고, 오른손이 랙의 구멍에 꽂는 과제를 인공지능 하나가 카메라와 관절값만 보고 배우는 과정을 따라가는 수업 노트북입니다. 파이썬을 조금 써 본 사람이면 됩니다. 로봇이나 시뮬레이션 경험은 필요 없습니다.

## 시작하기

1. 위의 **Open in Colab** 버튼을 누릅니다.
2. `런타임 → 런타임 유형 변경`에서 **L4 GPU 이상**을 고릅니다.
3. 위에서부터 셀을 차례로 실행합니다. 첫 셀이 이 저장소를 통째로 받아 오므로(약 30 MB) 따로 준비할 파일은 없습니다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `SO101_One_Tube_Colab.ipynb` | 학생이 실행하는 노트북. 설명, 질문, 직접 바꿔 볼 학습 코드 |
| `one_tube/` | 노트북이 불러오는 수업 도구 |
| `one_tube/station.py` | 작업대: 명령을 받아 물리를 진행하고 네 카메라 영상을 돌려줌 |
| `one_tube/judge.py` | 채점기: 다섯 단계와 실패 판정, 점수 |
| `one_tube/policy.py` | 정책 신경망과 정책을 실행하는 도구 |
| `one_tube/data.py` | 모방학습 자료 만들기와 검증 |
| `one_tube/viewer.py` | 실시간 3D 뷰어 |
| `one_tube/plots.py` | 그래프와 표 |
| `assets/station.mjb.xz` | 로봇 두 대, 작업대, 랙, 시험관, 카메라를 담은 MuJoCo 장면(압축) |
| `assets/replay.npz` | 시연 50편의 시작 상태와 명령 |
| `assets/*.pt` | 미리 학습한 정책 가중치(BC와 PPO 회차별) |
| `assets/lesson.json` | 시연 번호, 출발점, 학습 기록 요약, 평가 표 |

## 다루는 내용

| 단계 | 내용 |
|---|---|
| 1 | 작업대와 네 카메라 |
| 2 | 시연 한 편 재생과 채점 |
| 3 | 인공지능이 보는 것과 내보내는 것 |
| 4 | 모방학습(BC)과 실시간 3D 뷰어 |
| 5 | 배운 인공지능을 혼자 움직이게 하기 |
| 6 | 보상 설계 |
| 7 | 강화학습(PPO) 한 바퀴 |
| 8 | 1,024개 작업대로 한 실제 학습 기록 읽기 |

빈 모형 시험관을 다루는 시뮬레이션 전용 자료입니다. 여기서 얻은 명령을 실제 모터에 보내지 마세요. 강화학습은 진행 중인 실험이어서 끝까지 성공하는 가중치는 아직 없습니다.
