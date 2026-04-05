"""
모델 평가 스크립트: KMMLU, HAE-RAE Bench
기본 모델 vs SFT 모델 성능 비교.

사용법:
    python scripts/evaluate.py --model ./outputs/phase1-e2b-quick --base google/gemma-4-e2b-it
    python scripts/evaluate.py --model ./outputs/phase2-e4b-full --base google/gemma-4-e4b-it
"""

import argparse
import gc
import json
import logging
import re
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 한국어 테스트 프롬프트 (sanity check용)
TEST_PROMPTS = [
    "대한민국의 수도는 어디인가요?",
    "인공지능이란 무엇인지 간단히 설명해주세요.",
    "파이썬으로 피보나치 수열을 구현하는 코드를 작성해주세요.",
    "분개란 무엇인지 회계 용어로 설명해주세요.",
    "SAP ERP 시스템의 주요 모듈에 대해 알려주세요.",
    "한국의 전통 명절과 그 의미에 대해 설명해주세요.",
]


def load_model_for_eval(model_path: str):
    """평가용 모델 로드 (양자화 없이)"""
    logger.info(f"평가 모델 로딩: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def generate_response(
    model, tokenizer, prompt: str, max_new_tokens: int = 256, greedy: bool = False
) -> str:
    """단일 프롬프트에 대한 응답 생성"""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    gen_kwargs = dict(max_new_tokens=max_new_tokens)
    if greedy:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs.update(do_sample=True, temperature=0.7, top_p=0.9)

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response.strip()


# A/B/C/D 답 추출 정규식
_ANSWER_PATTERN = re.compile(r"[ABCD]")


def extract_answer(response: str) -> str:
    """응답에서 A/B/C/D 답 추출. '정답: B', 'The answer is C' 등 처리."""
    text = response.strip().upper()
    match = _ANSWER_PATTERN.search(text)
    return match.group(0) if match else ""


def run_sanity_check(model, tokenizer, model_name: str) -> dict:
    """6개 테스트 프롬프트로 sanity check"""
    logger.info(f"Sanity check 실행: {model_name}")
    results = []

    for prompt in TEST_PROMPTS:
        response = generate_response(model, tokenizer, prompt)
        has_korean = any("\uac00" <= c <= "\ud7af" for c in response)
        results.append({
            "prompt": prompt,
            "response": response[:200],  # 처음 200자만
            "has_korean": has_korean,
            "response_length": len(response),
        })
        logger.info(f"  Q: {prompt[:30]}... -> Korean: {has_korean}, Len: {len(response)}")

    korean_count = sum(1 for r in results if r["has_korean"])
    return {
        "model": model_name,
        "total": len(results),
        "korean_responses": korean_count,
        "results": results,
    }


def run_kmmlu_eval(model, tokenizer, model_name: str, num_samples: int = 100) -> dict:
    """
    KMMLU 벤치마크 평가 (샘플링).
    전체 35K 문제 중 num_samples개만 사용.
    """
    logger.info(f"KMMLU 평가 실행: {model_name} (samples={num_samples})")

    try:
        ds = load_dataset("HAERAE-HUB/KMMLU", split="test")
    except Exception as e:
        logger.warning(f"KMMLU 데이터셋 로드 실패: {e}")
        return {"model": model_name, "benchmark": "KMMLU", "error": str(e)}

    if num_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(num_samples))

    correct = 0
    total = 0

    for row in ds:
        question = row.get("question", "")
        choices = row.get("choices", [])
        answer_idx = row.get("answer", 0)

        if not question or not choices:
            continue

        # 선택지 포맷
        choices_text = "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(choices))
        prompt = f"다음 문제의 정답을 A, B, C, D 중 하나로 답하세요.\n\n{question}\n\n{choices_text}\n\n정답:"

        response = generate_response(model, tokenizer, prompt, max_new_tokens=5, greedy=True)
        predicted = extract_answer(response)

        expected = chr(65 + answer_idx) if isinstance(answer_idx, int) else str(answer_idx).upper()[:1]

        if predicted == expected:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0
    logger.info(f"KMMLU 결과: {correct}/{total} ({accuracy*100:.1f}%)")

    return {
        "model": model_name,
        "benchmark": "KMMLU",
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
    }


def run_haerae_eval(model, tokenizer, model_name: str, num_samples: int = 100) -> dict:
    """
    HAE-RAE Bench 평가 (샘플링).
    한국어 문화/언어 이해도 측정.
    """
    logger.info(f"HAE-RAE 평가 실행: {model_name} (samples={num_samples})")

    try:
        ds = load_dataset("HAERAE-HUB/HAE_RAE_BENCH", split="test")
    except Exception as e:
        logger.warning(f"HAE-RAE 데이터셋 로드 실패: {e}")
        return {"model": model_name, "benchmark": "HAE-RAE", "error": str(e)}

    if num_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(num_samples))

    correct = 0
    total = 0

    for row in ds:
        question = row.get("question", "")
        choices = row.get("choices", [])
        answer_idx = row.get("answer", 0)

        if not question or not choices:
            continue

        choices_text = "\n".join(f"{chr(65+i)}) {c}" for i, c in enumerate(choices))
        prompt = f"다음 문제의 정답을 선택하세요.\n\n{question}\n\n{choices_text}\n\n정답:"

        response = generate_response(model, tokenizer, prompt, max_new_tokens=5, greedy=True)
        predicted = extract_answer(response)

        expected = chr(65 + answer_idx) if isinstance(answer_idx, int) else str(answer_idx).upper()[:1]

        if predicted == expected:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0
    logger.info(f"HAE-RAE 결과: {correct}/{total} ({accuracy*100:.1f}%)")

    return {
        "model": model_name,
        "benchmark": "HAE-RAE",
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
    }


def main():
    parser = argparse.ArgumentParser(description="Gemma 4 Korean SFT 평가")
    parser.add_argument("--model", required=True, help="SFT 모델 경로")
    parser.add_argument("--base", default=None, help="기본 모델 (비교용)")
    parser.add_argument("--kmmlu-samples", type=int, default=100, help="KMMLU 샘플 수")
    parser.add_argument("--haerae-samples", type=int, default=100, help="HAE-RAE 샘플 수")
    parser.add_argument("--output", default="eval_results.json", help="결과 저장 경로")
    parser.add_argument("--sanity-only", action="store_true", help="sanity check만 실행")
    args = parser.parse_args()

    results = {"sft": {}, "base": {}}

    # SFT 모델 평가
    sft_model, sft_tokenizer = load_model_for_eval(args.model)
    results["sft"]["sanity"] = run_sanity_check(sft_model, sft_tokenizer, args.model)

    if not args.sanity_only:
        results["sft"]["kmmlu"] = run_kmmlu_eval(sft_model, sft_tokenizer, args.model, args.kmmlu_samples)
        results["sft"]["haerae"] = run_haerae_eval(sft_model, sft_tokenizer, args.model, args.haerae_samples)

    # 기본 모델 비교 (선택)
    if args.base:
        del sft_model, sft_tokenizer
        gc.collect()
        torch.cuda.empty_cache()

        base_model, base_tokenizer = load_model_for_eval(args.base)
        results["base"]["sanity"] = run_sanity_check(base_model, base_tokenizer, args.base)

        if not args.sanity_only:
            results["base"]["kmmlu"] = run_kmmlu_eval(base_model, base_tokenizer, args.base, args.kmmlu_samples)
            results["base"]["haerae"] = run_haerae_eval(base_model, base_tokenizer, args.base, args.haerae_samples)

    # 결과 저장
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"평가 결과 저장: {args.output}")

    # 비교 요약 출력
    if args.base and not args.sanity_only:
        print("\n" + "=" * 60)
        print("평가 결과 비교")
        print("=" * 60)
        for bench in ["kmmlu", "haerae"]:
            sft_acc = results["sft"].get(bench, {}).get("accuracy", 0)
            base_acc = results["base"].get(bench, {}).get("accuracy", 0)
            diff = sft_acc - base_acc
            print(f"  {bench.upper():10s}: Base {base_acc*100:.1f}% -> SFT {sft_acc*100:.1f}% ({diff*100:+.1f}%)")
        print("=" * 60)


if __name__ == "__main__":
    main()
