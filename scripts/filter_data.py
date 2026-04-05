"""
데이터 품질 필터링: 최소 길이, 중복 제거, 한국어 비율 필터
Phase 2 전에 실행하여 대규모 데이터셋의 노이즈를 제거합니다.
"""

import argparse
import hashlib
import logging
import re
from datasets import load_dataset, Dataset

logger = logging.getLogger(__name__)

# 한국어 유니코드 범위
KOREAN_PATTERN = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f\ua960-\ua97f\ud7b0-\ud7ff]")


def count_korean_chars(text: str) -> int:
    """텍스트에서 한국어 문자 수를 카운트"""
    return len(KOREAN_PATTERN.findall(text))


def korean_ratio(text: str) -> float:
    """텍스트에서 한국어 문자 비율 (공백 제외)"""
    text_no_space = text.replace(" ", "").replace("\n", "").replace("\t", "")
    if not text_no_space:
        return 0.0
    return count_korean_chars(text_no_space) / len(text_no_space)


def get_text_hash(text: str) -> str:
    """텍스트의 MD5 해시 (중복 제거용)"""
    return hashlib.md5(text.strip().lower().encode("utf-8")).hexdigest()


def filter_dataset(
    dataset: Dataset,
    min_length: int = 10,
    min_korean_ratio: float = 0.3,
    remove_duplicates: bool = True,
) -> Dataset:
    """
    데이터셋 품질 필터링.

    Args:
        dataset: messages 컬럼이 있는 Dataset
        min_length: 최소 토큰 수 (대략적, 문자 기준)
        min_korean_ratio: assistant 응답의 최소 한국어 문자 비율
        remove_duplicates: 중복 제거 여부

    Returns:
        필터링된 Dataset
    """
    original_count = len(dataset)
    seen_hashes = set()
    filtered_indices = []

    for i, row in enumerate(dataset):
        messages = row.get("messages", [])
        if not messages or len(messages) < 2:
            continue

        # 전체 텍스트 추출
        all_text = " ".join(m.get("content", "") for m in messages)

        # 최소 길이 필터
        if len(all_text) < min_length:
            continue

        # 한국어 비율 필터 (assistant 응답 기준)
        assistant_texts = [
            m["content"] for m in messages
            if m.get("role") == "assistant" and m.get("content")
        ]
        if assistant_texts:
            avg_ratio = sum(korean_ratio(t) for t in assistant_texts) / len(assistant_texts)
            if avg_ratio < min_korean_ratio:
                continue

        # 중복 제거
        if remove_duplicates:
            text_hash = get_text_hash(all_text)
            if text_hash in seen_hashes:
                continue
            seen_hashes.add(text_hash)

        filtered_indices.append(i)

    filtered = dataset.select(filtered_indices)
    removed = original_count - len(filtered)

    pct = (removed / original_count * 100) if original_count > 0 else 0.0
    logger.info(
        f"필터링 결과: {original_count} -> {len(filtered)} "
        f"({removed}건 제거, {pct:.1f}%)"
    )

    return filtered


def main():
    parser = argparse.ArgumentParser(description="데이터셋 품질 필터링")
    parser.add_argument("--input", required=True, help="입력 데이터셋 경로 (HF 포맷)")
    parser.add_argument("--output", required=True, help="출력 데이터셋 경로")
    parser.add_argument("--min-length", type=int, default=10, help="최소 텍스트 길이")
    parser.add_argument("--min-korean-ratio", type=float, default=0.3, help="최소 한국어 비율")
    parser.add_argument("--no-dedup", action="store_true", help="중복 제거 비활성화")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    dataset = load_dataset("json", data_files=args.input, split="train")
    filtered = filter_dataset(
        dataset,
        min_length=args.min_length,
        min_korean_ratio=args.min_korean_ratio,
        remove_duplicates=not args.no_dedup,
    )
    filtered.save_to_disk(args.output)
    logger.info(f"저장 완료: {args.output}")


if __name__ == "__main__":
    main()
