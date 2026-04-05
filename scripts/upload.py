"""
HuggingFace Hub 업로드 스크립트.
LoRA 어댑터만 또는 병합된 전체 모델 업로드.

사용법:
    python scripts/upload.py --model ./outputs/phase2-e4b-full --hub-id hoin1218/gemma-4-e4b-korean-sft
    python scripts/upload.py --model ./outputs/phase2-e4b-full --hub-id hoin1218/gemma-4-e4b-korean-sft --merge
"""

import argparse
import logging
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def upload_model(
    model_path: str,
    hub_model_id: str,
    merge_lora: bool = False,
    base_model: str = None,
    private: bool = False,
):
    """
    모델을 HuggingFace Hub에 업로드.

    Args:
        model_path: 로컬 모델 경로
        hub_model_id: HF Hub 모델 ID (예: "hoin1218/gemma-4-e4b-korean-sft")
        merge_lora: LoRA를 기본 모델에 병합 후 업로드
        base_model: 병합 시 기본 모델 이름 (merge_lora=True일 때 필요)
        private: 비공개 모델 여부
    """
    logger.info(f"업로드 준비: {model_path} -> {hub_model_id}")

    if merge_lora:
        if not base_model:
            raise ValueError("--merge 사용 시 --base-model이 필요합니다.")

        logger.info(f"LoRA 병합: {base_model} + {model_path}")

        # 기본 모델 로드
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map="cpu",  # 병합은 CPU에서 (메모리 30GB+ 필요)
        )

        # LoRA 어댑터 병합
        model = PeftModel.from_pretrained(base, model_path)
        model = model.merge_and_unload()

        tokenizer = AutoTokenizer.from_pretrained(model_path)

        # 병합된 모델 업로드
        logger.info(f"병합 모델 업로드: {hub_model_id}")
        model.push_to_hub(hub_model_id, private=private)
        tokenizer.push_to_hub(hub_model_id, private=private)

    else:
        # LoRA 어댑터만 업로드
        logger.info(f"LoRA 어댑터 업로드: {hub_model_id}")
        api = HfApi()
        api.create_repo(hub_model_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=model_path,
            repo_id=hub_model_id,
            repo_type="model",
        )

    logger.info(f"업로드 완료: https://huggingface.co/{hub_model_id}")


def main():
    parser = argparse.ArgumentParser(description="HuggingFace Hub 모델 업로드")
    parser.add_argument("--model", required=True, help="로컬 모델 경로")
    parser.add_argument("--hub-id", required=True, help="HF Hub 모델 ID")
    parser.add_argument("--merge", action="store_true", help="LoRA를 기본 모델에 병합")
    parser.add_argument("--base-model", default=None, help="기본 모델 (--merge 사용 시)")
    parser.add_argument("--private", action="store_true", help="비공개 모델")
    args = parser.parse_args()

    upload_model(
        model_path=args.model,
        hub_model_id=args.hub_id,
        merge_lora=args.merge,
        base_model=args.base_model,
        private=args.private,
    )


if __name__ == "__main__":
    main()
