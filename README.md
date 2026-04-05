# Gemma 4 Korean SFT

Google Gemma 4 모델을 ~112만건의 한국어 데이터셋으로 fine-tuning하는 프로젝트.
QLoRA 4-bit + Flash Attention 2로 RunPod H100 한 대에서 학습 가능.

## 3-Phase 학습 계획

| Phase | 모델 | 데이터 | 시간 | 비용 | 목적 |
|-------|------|--------|------|------|------|
| 1 | E2B (2.3B) | 5만건 | ~2시간 | ~$7 | 파이프라인 검증 |
| 2 | E4B (4.5B) | 112만건 | 12-48시간 | ~$40-160 | 본격 학습, HF 배포 |
| 3 | 26B-A4B (MoE) | TBD | TBD | TBD | 회계/SAP 도메인 특화 |

## 데이터셋 (총 ~112만건)

| 데이터셋 | 건수 | 포맷 |
|----------|------|------|
| heegyu/open-korean-instructions | ~913K | usr/bot |
| beomi/KoAlpaca-v1.1a | ~21K | instruction/output |
| maywell/korean_textbooks | 100K | body/answer |
| MrBananaHuman/kor_soap_opera | ~40K | conversation |
| heegyu/namuwiki-extracted | 50K | title/text |

모든 데이터셋은 통일된 chat 형식(`messages: [{role, content}]`)으로 자동 변환됩니다.

## 빠른 시작 (RunPod H100)

### 1. 환경 설정

```bash
git clone https://github.com/your-repo/gemma4-korean-sft.git
cd gemma4-korean-sft

# HuggingFace 토큰 설정
cp .env.example .env
nano .env  # HF_TOKEN=hf_your_token_here 입력

# RunPod 환경 자동 설정 (패키지 설치, Flash Attention, GPU 확인)
bash setup_runpod.sh
```

### 2. Phase 1 실행 (빠른 검증)

```bash
python scripts/train.py --config configs/phase1_quick.yaml
```

Phase 1 Go/No-Go 체크리스트:
- Loss가 수렴하는가? (마지막 100 steps 감소 추세)
- 테스트 프롬프트에 한국어로 응답하는가?
- 데이터 포맷 변환 오류 0건인가?
- OOM 없이 완료되는가?

### 3. Phase 2 실행 (본격 학습)

```bash
python scripts/train.py --config configs/phase2_e4b_full.yaml
```

학습 중단 후 재개:
```bash
python scripts/train.py --config configs/phase2_e4b_full.yaml --resume
```

### 4. 평가

```bash
# Sanity check (6개 한국어 프롬프트)
python scripts/evaluate.py --model ./outputs/phase2-e4b-full --sanity

# KMMLU 벤치마크
python scripts/evaluate.py --model ./outputs/phase2-e4b-full --kmmlu

# HAE-RAE Bench
python scripts/evaluate.py --model ./outputs/phase2-e4b-full --haerae
```

### 5. HuggingFace 업로드

```bash
# LoRA 어댑터만 업로드
python scripts/upload.py --model ./outputs/phase2-e4b-full --repo hoin1218/gemma-4-e4b-korean-sft

# LoRA 병합 후 전체 모델 업로드 (CPU, 30GB+ RAM 필요)
python scripts/upload.py --model ./outputs/phase2-e4b-full --repo hoin1218/gemma-4-e4b-korean-sft --merge
```

## HuggingFace 토큰 설정

모델 다운로드와 업로드에 HuggingFace 토큰이 필요합니다.

1. https://huggingface.co/settings/tokens 에서 토큰 발급
2. `.env` 파일에 입력:
   ```
   HF_TOKEN=hf_your_token_here
   ```
3. 또는 환경변수로 직접 설정:
   ```bash
   export HF_TOKEN=hf_your_token_here
   ```

## 프로젝트 구조

```
gemma4-korean-sft/
├── configs/
│   ├── phase1_quick.yaml      # E2B 빠른 검증
│   ├── phase2_e4b_full.yaml   # E4B 본격 학습
│   └── phase3_26b_full.yaml   # 26B MoE (예정)
├── scripts/
│   ├── train.py               # 학습 메인
│   ├── data_utils.py          # 데이터 로딩 및 포맷 변환
│   ├── model_utils.py         # 모델/LoRA/Collator
│   ├── filter_data.py         # 품질 필터링
│   ├── evaluate.py            # KMMLU, HAE-RAE 평가
│   └── upload.py              # HuggingFace 업로드
├── tests/                     # 54개 테스트
├── data/
│   └── README.md              # 데이터셋 상세 설명
├── setup_runpod.sh            # RunPod 환경 설정
├── .env.example               # 토큰 템플릿
└── requirements.txt
```

## Gemma 4 주의사항

이 프로젝트는 Gemma 4의 알려진 3가지 이슈를 이미 처리합니다:

1. **transformers>=5.5.0 필수**: 5.4.0(stable)은 gemma4 모델 타입을 인식하지 못함
2. **PEFT exclude_modules**: Gemma4ClippableLinear를 처리하지 못해 vision_tower, audio_tower 제외 필요
3. **mm_token_type_ids**: 텍스트 전용 학습에서도 필요, 커스텀 DataCollator로 자동 추가

## 테스트

```bash
python -m pytest tests/ -v
```

## 라이선스

학습 코드: MIT
모델 가중치: Gemma License (Google)
