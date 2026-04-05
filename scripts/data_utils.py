"""
데이터 유틸리티: 데이터셋 로딩, 포맷 변환, 병합
"""

import logging
from typing import Optional
from datasets import load_dataset, concatenate_datasets, Dataset

logger = logging.getLogger(__name__)


# 포맷별 변환 매핑 (if/elif 체인 대신 dict 사용)
# 각 함수는 데이터셋의 한 row를 받아 {"role": ..., "content": ...} 메시지 리스트를 반환
FORMAT_MAP = {
    "usr_bot": lambda row: _convert_usr_bot(row),
    "instruction_output": lambda row: _convert_instruction_output(row),
    "prompt_answer": lambda row: _convert_prompt_answer(row),
    "body_answer": lambda row: _convert_body_answer(row),
    "conversation": lambda row: _convert_conversation(row),
    "title_text": lambda row: _convert_title_text(row),
}


def _convert_usr_bot(row: dict) -> list[dict]:
    """<usr> / <bot> 태그 형식 (open-korean-instructions), 멀티턴 지원"""
    text = row.get("text", "") or row.get("output", "")
    if not text:
        return []

    messages = []
    # <usr>와 <bot> 태그로 멀티턴 분리
    parts = text.split("<bot>")
    for i, part in enumerate(parts):
        if i == 0:
            # 첫 파트: <usr> 태그 제거 후 user 메시지
            user_text = part.replace("<usr>", "").strip()
            if user_text:
                messages.append({"role": "user", "content": user_text})
        else:
            # <bot> 이후: <usr>로 다시 분리하여 bot/user 쌍 추출
            sub_parts = part.split("<usr>")
            bot_text = sub_parts[0].strip()
            if bot_text:
                messages.append({"role": "assistant", "content": bot_text})
            if len(sub_parts) > 1:
                user_text = sub_parts[1].strip()
                if user_text:
                    messages.append({"role": "user", "content": user_text})

    # 최소 user + assistant 쌍이 있어야 유효
    if len(messages) < 2:
        return []
    # 마지막이 user로 끝나면 불완전한 턴 제거
    if messages[-1]["role"] == "user":
        messages = messages[:-1]
    return messages


def _convert_instruction_output(row: dict) -> list[dict]:
    """instruction / output 형식 (KoAlpaca)"""
    instruction = (row.get("instruction", "") or "").strip()
    output = (row.get("output", "") or "").strip()
    if not instruction or not output:
        return []
    return [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": output},
    ]


def _convert_prompt_answer(row: dict) -> list[dict]:
    """prompt / answer 형식"""
    prompt = (row.get("prompt", "") or "").strip()
    answer = (row.get("answer", "") or "").strip()
    if not prompt or not answer:
        return []
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]


def _convert_body_answer(row: dict) -> list[dict]:
    """body / answer 형식 (korean_textbooks)"""
    body = (row.get("body", "") or "").strip()
    answer = (row.get("answer", "") or "").strip()
    if not body or not answer:
        return []
    return [
        {"role": "user", "content": body},
        {"role": "assistant", "content": answer},
    ]


def _convert_conversation(row: dict) -> list[dict]:
    """conversation list 형식 (korean_safe_conversation)"""
    conversation = row.get("conversation", [])
    if not conversation or not isinstance(conversation, list):
        return []

    messages = []
    for turn in conversation:
        role = turn.get("role", "")
        content = (turn.get("content", "") or "").strip()
        if role in ("user", "human") and content:
            messages.append({"role": "user", "content": content})
        elif role in ("assistant", "bot", "gpt") and content:
            messages.append({"role": "assistant", "content": content})
    return messages


def _convert_title_text(row: dict) -> list[dict]:
    """title / text 형식 (wikipedia-korean) -> instruction 합성"""
    title = (row.get("title", "") or "").strip()
    text = (row.get("text", "") or row.get("content", "") or "").strip()
    if not title or not text:
        return []

    # instruction 합성: title을 질문으로 변환
    instruction = f"{title}에 대해 자세히 설명해주세요."
    return [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": text},
    ]


def format_to_chat(row: dict, fmt: str) -> dict:
    """
    단일 row를 chat 형식으로 변환.

    Args:
        row: 데이터셋의 한 행
        fmt: FORMAT_MAP의 키 (usr_bot, instruction_output, ...)

    Returns:
        {"messages": [{"role": ..., "content": ...}, ...]}
        변환 실패 시 {"messages": []} 반환
    """
    converter = FORMAT_MAP.get(fmt)
    if converter is None:
        raise ValueError(
            f"알 수 없는 데이터 포맷: '{fmt}'. "
            f"지원 포맷: {list(FORMAT_MAP.keys())}"
        )

    try:
        messages = converter(row)
    except Exception as e:
        logger.warning(f"포맷 변환 실패 (fmt={fmt}): {e}")
        messages = []

    return {"messages": messages}


def load_and_merge_datasets(dataset_configs: list[dict]) -> Dataset:
    """
    여러 데이터셋을 로드하고 chat 형식으로 변환 후 병합.

    Args:
        dataset_configs: config의 datasets 리스트
            [{"name": "...", "split": "train", "max_samples": N, "format": "..."}]

    Returns:
        병합된 Dataset (messages 컬럼)
    """
    all_datasets = []
    total_format_errors = 0

    for cfg in dataset_configs:
        name = cfg["name"]
        split = cfg.get("split", "train")
        max_samples = cfg.get("max_samples")
        fmt = cfg["format"]

        logger.info(f"데이터셋 로딩: {name} (split={split}, max_samples={max_samples})")

        try:
            ds = load_dataset(name, split=split)
        except Exception as e:
            logger.error(f"데이터셋 로딩 실패: {name} - {e}")
            continue

        if max_samples and max_samples < len(ds):
            ds = ds.shuffle(seed=42).select(range(max_samples))

        # 포맷 변환
        ds = ds.map(
            lambda row: format_to_chat(row, fmt),
            remove_columns=ds.column_names,
            desc=f"포맷 변환: {name}",
        )

        # 빈 메시지 필터링
        before_count = len(ds)
        ds = ds.filter(lambda x: len(x["messages"]) >= 2)
        after_count = len(ds)
        errors = before_count - after_count
        total_format_errors += errors

        if errors > 0:
            logger.warning(
                f"{name}: {errors}/{before_count}건 변환 실패 ({errors/before_count*100:.1f}%)"
            )

        logger.info(f"{name}: {after_count}건 로드 완료")
        all_datasets.append(ds)

    if not all_datasets:
        raise RuntimeError("로드된 데이터셋이 없습니다.")

    merged = concatenate_datasets(all_datasets)
    merged = merged.shuffle(seed=42)

    logger.info(
        f"전체 데이터셋: {len(merged)}건 (포맷 변환 오류: {total_format_errors}건)"
    )

    return merged, total_format_errors
