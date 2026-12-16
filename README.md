# 양팔 SO-ARM101로 시험관 하나 옮기기

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jcjeong-modu/soarm101-microfactory/blob/main/SO101_One_Tube_Colab.ipynb)

MuJoCo 시뮬레이션에서 왼손이 누운 시험관을 들어 오른손에 건네고, 오른손이 랙의 구멍에 꽂는 과제를 인공지능 하나가 카메라와 관절값만 보고 배우는 과정을 따라가는 수업 노트북입니다. 파이썬을 조금 써 본 사람이면 됩니다. 로봇이나 시뮬레이션 경험은 필요 없습니다.

## 시작하기

1. 위의 **Open in Colab** 버튼을 누릅니다.
2. `런타임 → 런타임 유형 변경`에서 **L4 GPU 이상**을 고릅니다.
3. 위에서부터 셀을 차례로 실행합니다. 수업 자료(약 60 MB)는 노트북이 이 저장소의 [릴리스](https://github.com/jcjeong-modu/soarm101-microfactory/releases/latest)에서 내려받습니다.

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
