"""
모델 유틸리티: 모델 로딩, QLoRA 설정, 커스텀 데이터 콜레이터
"""

import logging
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

logger = logging.getLogger(__name__)


def load_model(config: dict):
    """
    Gemma 4 모델과 토크나이저를 로드.
    QLoRA 4-bit 양자화 적용.

    Args:
        config: YAML 설정 dict

    Returns:
        (model, tokenizer) 튜플
    """
    model_name = config["model"]["name"]
    quant_config = config.get("quantization", {})

    logger.info(f"모델 로딩: {model_name}")

    # BitsAndBytes 4-bit 양자화 설정
    bnb_config = None
    if quant_config.get("load_in_4bit", False):
        compute_dtype = getattr(torch, quant_config.get("bnb_4bit_compute_dtype", "bfloat16"))
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_config.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=quant_config.get("bnb_4bit_use_double_quant", True),
        )

    # 모델 로드
    model_kwargs = {
        "torch_dtype": getattr(torch, config["model"].get("torch_dtype", "bfloat16")),
        "device_map": "auto",
        "attn_implementation": "flash_attention_2",
    }
    if bnb_config:
        model_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    # 토크나이저 로드
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"모델 로드 완료: {model_name} (params: {model.num_parameters():,})")

    return model, tokenizer


def apply_lora(model, config: dict):
    """
    LoRA 어댑터 적용.

    Args:
        model: 로드된 모델
        config: YAML 설정 dict

    Returns:
        LoRA가 적용된 PEFT 모델
    """
    lora_config = config["lora"]

    # kbit 학습 준비
    model = prepare_model_for_kbit_training(model)

    # LoRA 설정
    # Gemma 4 bug: exclude_modules로 vision/audio encoder 제외
    peft_config = LoraConfig(
        r=lora_config.get("r", 16),
        lora_alpha=lora_config.get("lora_alpha", 32),
        lora_dropout=lora_config.get("lora_dropout", 0.05),
        target_modules=lora_config.get("target_modules", [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]),
        modules_to_save=None,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # exclude_modules 처리 (Gemma4ClippableLinear 회피)
    exclude = lora_config.get("exclude_modules", [])
    if exclude:
        peft_config.exclude_modules = exclude

    model = get_peft_model(model, peft_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"LoRA 적용: {trainable_params:,} / {total_params:,} "
        f"({trainable_params / total_params * 100:.2f}% trainable)"
    )

    return model


class Gemma4DataCollator(DataCollatorForSeq2Seq):
    """
    Gemma 4 커스텀 데이터 콜레이터.

    Gemma 4 bug: text-only 학습에도 mm_token_type_ids가 필요.
    이 콜레이터는 기본 DataCollatorForSeq2Seq를 확장하여
    mm_token_type_ids를 자동으로 추가합니다.
    """

    def __call__(self, features, return_tensors=None):
        batch = super().__call__(features, return_tensors=return_tensors)

        # Gemma 4: text-only 학습에도 mm_token_type_ids 필요
        # 모든 토큰을 text type (0)으로 설정
        if "mm_token_type_ids" not in batch and "input_ids" in batch:
            batch["mm_token_type_ids"] = torch.zeros_like(batch["input_ids"])

        return batch
