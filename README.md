# Online Shoppers Purchasing Intention Prediction

**[2026-1] Machine Learning Term Project**

쇼핑몰 방문자 세션 데이터를 기반으로 구매 의도를 예측합니다.

---

## Problem Statement

온라인 쇼핑몰에서 방문자의 행동 패턴(페이지 체류 시간, 이탈률, 방문 유형 등)을 분석해
실제 구매로 이어질지를 예측합니다. 전환율이 낮은 e-commerce 환경에서 마케팅 자원을
구매 가능성이 높은 방문자에게 집중하는 데 활용할 수 있습니다.

## Dataset

| 항목 | 내용 |
|------|------|
| 출처 | UCI ML Repository — Online Shoppers Purchasing Intention |
| 크기 | 12,330행 / 18 피처 |
| 타깃 | Revenue (구매: ~15% / 미구매: ~85%) |
| 라이선스 | CC BY 4.0 (학술 이용 가능) |

## Project Structure

```
ML Term Project/
├── data/
│   └── raw/
│       └── online_shoppers_intention.csv
├── notebooks/
│   ├── 01_eda.ipynb          # 탐색적 데이터 분석
│   └── 02_modeling.ipynb     # 전처리 + 모델 학습 + 평가
├── models/                   # 저장된 모델 파일
├── results/
│   └── figures/              # 그래프 출력
├── src/
│   └── __init__.py
├── eda.py                    # 탐색적 데이터 분석
├── modeling.py               # 전처리 + 모델 학습 + 평가
├── requirements.txt
└── README.md
```

## Models & Approach

| 모델 | 튜닝 파라미터 | 역할 |
|------|--------------|------|
| Logistic Regression | C | Baseline |
| Decision Tree | max_depth, min_samples_split | — |
| Random Forest | n_estimators, max_depth | — |
| SVM (RBF kernel) | C, gamma | — |

- **전처리**: StandardScaler + One-Hot Encoding, `class_weight='balanced'`
- **분할**: Train 70% / Val 15% / Test 15% (Stratified)
- **튜닝 기준**: Validation AUC-ROC
- **평가 지표**: AUC-ROC, F1 (macro)

## Setup

```bash
pip install -r requirements.txt
python eda.py        # EDA 및 시각화
python modeling.py   # 모델 학습 + 평가 (데이터 자동 다운로드)
```

## AI Tool Usage Disclosure

Generative AI (Claude)를 코드 설계 및 구조화에 활용했습니다.
실험 설계, 분석, 결론은 프로젝트 저자 본인의 작업입니다.
