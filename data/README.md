# 데이터셋

## 사용 데이터셋 (총 ~112만건)

| 데이터셋 | 건수 | 포맷 | 설명 |
|----------|------|------|------|
| heegyu/open-korean-instructions | ~913K | usr/bot | 메인 한국어 instruction 데이터 |
| beomi/KoAlpaca-v1.1a | ~21K | instruction/output | 한국어 instruction following |
| maywell/korean_textbooks | 100K (샘플) | body/answer | 한국어 학습 텍스트 |
| MrBananaHuman/kor_soap_opera | ~40K | conversation | 한국어 안전 대화 (human-reviewed) |
| heegyu/namuwiki-extracted | 50K (샘플) | title/text | 한국어 지식 베이스 (wikipedia) |

## 포맷 변환

모든 데이터셋은 `scripts/data_utils.py`의 `format_to_chat()`을 통해
통일된 chat 형식으로 변환됩니다:

```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

## 품질 필터링

Phase 2 전에 `scripts/filter_data.py`로 필터링:
- 최소 길이: 10자
- 한국어 비율: assistant 응답의 30% 이상
- 중복 제거: MD5 해시 기반
