# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0.0] - 2026-04-06

### Added
- 3-Phase 학습 파이프라인 (E2B 검증, E4B 본격 학습, 26B MoE)
- 5개 한국어 데이터셋(~112만건) 로딩 및 6가지 포맷 자동 변환
- QLoRA 4-bit + Flash Attention 2 기반 학습 (RunPod H100 최적화)
- Gemma 4 Day-Zero 버그 3건 자동 처리 (transformers>=5.5.0, exclude_modules, mm_token_type_ids)
- 데이터 품질 필터링 (최소 길이, 한국어 비율, MD5 중복 제거)
- KMMLU + HAE-RAE Bench 한국어 평가
- HuggingFace Hub 업로드 (LoRA 또는 병합 모델)
- Phase 1 Go/No-Go 자동 체크 (loss 수렴, 한국어 응답, 포맷 오류 0건, OOM 없음)
- 체크포인트 저장 및 학습 재개 지원
- RunPod H100 원클릭 환경 설정 스크립트
- 54개 테스트 (포맷 변환 22개, 필터링 18개, 설정 검증 9개, 기타 5개)
