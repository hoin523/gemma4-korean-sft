# TODOS

## Phase 3 준비

### 회계/SAP 도메인 데이터셋 수집
**What:** 회계 계정과목, 전표 샘플, SAP 조작 시나리오 데이터 수집
**Why:** Phase 3 도메인 특화의 핵심. 데이터 없이는 SAP AI를 만들 수 없음
**Context:** Phase 2에서 한국어 SFT가 성공적으로 완료된 후, 도메인 특화 데이터를 수집하여 Phase 3 fine-tuning에 사용. SAP 전표 입력, 계정과목 분류, 결산 프로세스 등의 시나리오 포함. Phase 2 결과에 따라 데이터 수집 방향이 달라질 수 있음.
**Depends on:** Phase 2 학습 완료
**Added:** 2026-04-06 by /plan-eng-review

### KMMLU-Pro 벤치마크 추가
**What:** KMMLU-Pro(전문자격시험 기반) 벤치마크로 도메인 능력 평가
**Why:** 회계 AI로서의 가치를 증명하려면 일반 KMMLU뿐 아니라 전문 도메인 벤치마크가 필요
**Context:** KMMLU-Pro는 한국 국가전문자격시험 기반으로 구성. 회계/세무 과목이 포함되어 있어 도메인 특화 모델의 성능을 정량적으로 측정 가능. HF 모델 카드에 전문 벤치마크 점수 제공.
**Depends on:** evaluate.py 기본 구현 (KMMLU + HAE-RAE)
**Added:** 2026-04-06 by /plan-eng-review
