"""
Gemma 4 Korean SFT 메인 학습 스크립트.

사용법:
    python scripts/train.py --config configs/phase1_quick.yaml
    python scripts/train.py --config configs/phase2_e4b_full.yaml --resume
"""

import argparse
import logging
import re
import sys
from pathlib import Path

import yaml
from transformers import TrainingArguments
from trl import SFTTrainer

# 프로젝트 루트를 path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.data_utils import load_and_merge_datasets
from scripts.model_utils import load_model, apply_lora, Gemma4DataCollator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """YAML 설정 파일 로드 및 검증"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 필수 키 검증
    required_keys = ["model", "training", "datasets"]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"설정 파일에 필수 키가 없습니다: '{key}'")

    if "name" not in config["model"]:
        raise ValueError("설정 파일에 'model.name'이 필요합니다.")

    if not config["datasets"]:
        raise ValueError("설정 파일에 최소 1개의 데이터셋이 필요합니다.")

    # 데이터셋 format 값 검증
    from scripts.data_utils import FORMAT_MAP
    for ds_cfg in config["datasets"]:
        fmt = ds_cfg.get("format", "")
        if fmt not in FORMAT_MAP:
            raise ValueError(
                f"데이터셋 '{ds_cfg.get('name', '?')}'의 format '{fmt}'이 유효하지 않습니다. "
                f"지원 포맷: {list(FORMAT_MAP.keys())}"
            )

    return config


def train(config: dict, resume: bool = False):
    """학습 실행"""
    training_cfg = config["training"]
    output_dir = training_cfg["output_dir"]

    # 1. 모델 로드
    logger.info("=" * 60)
    logger.info("Step 1: 모델 로딩")
    logger.info("=" * 60)
    model, tokenizer = load_model(config)

    # 2. LoRA 적용
    logger.info("=" * 60)
    logger.info("Step 2: LoRA 적용")
    logger.info("=" * 60)
    model = apply_lora(model, config)

    # 3. 데이터셋 로드 및 병합
    logger.info("=" * 60)
    logger.info("Step 3: 데이터셋 로딩")
    logger.info("=" * 60)
    dataset, format_errors = load_and_merge_datasets(config["datasets"])
    logger.info(f"학습 데이터: {len(dataset)}건, 포맷 오류: {format_errors}건")

    # Go/No-Go 체크: 포맷 오류 한도 확인
    go_no_go = config.get("go_no_go", {})
    max_errors = go_no_go.get("max_format_errors", -1)
    if max_errors >= 0 and format_errors > max_errors:
        raise RuntimeError(
            f"포맷 변환 오류가 한도를 초과했습니다: {format_errors} > {max_errors}"
        )

    # 4. TrainingArguments 설정
    logger.info("=" * 60)
    logger.info("Step 4: 학습 설정")
    logger.info("=" * 60)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=training_cfg.get("num_train_epochs", 1),
        per_device_train_batch_size=training_cfg.get("per_device_train_batch_size", 4),
        gradient_accumulation_steps=training_cfg.get("gradient_accumulation_steps", 4),
        learning_rate=training_cfg.get("learning_rate", 2e-4),
        lr_scheduler_type=training_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=training_cfg.get("warmup_ratio", 0.05),
        gradient_checkpointing=training_cfg.get("gradient_checkpointing", True),
        bf16=training_cfg.get("bf16", True),
        tf32=training_cfg.get("tf32", True),
        optim=training_cfg.get("optim", "paged_adamw_8bit"),
        dataloader_num_workers=training_cfg.get("dataloader_num_workers", 4),
        logging_steps=training_cfg.get("logging_steps", 10),
        save_steps=training_cfg.get("save_steps", 500),
        save_total_limit=training_cfg.get("save_total_limit", 3),
        seed=training_cfg.get("seed", 42),
        report_to="none",
        remove_unused_columns=False,
    )

    # 5. 커스텀 데이터 콜레이터 (Gemma 4 mm_token_type_ids bug)
    data_collator = Gemma4DataCollator(
        tokenizer=tokenizer,
        padding=True,
    )

    # 6. SFTTrainer 설정
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        max_seq_length=training_cfg.get("max_seq_length", 2048),
        packing=training_cfg.get("packing", False),
    )

    # 7. 학습 시작
    logger.info("=" * 60)
    logger.info("Step 5: 학습 시작")
    logger.info("=" * 60)

    resume_from = None
    if resume:
        # 가장 최근 checkpoint 찾기
        output_path = Path(output_dir)
        def _checkpoint_num(p):
            m = re.search(r"checkpoint-(\d+)", p.name)
            return int(m.group(1)) if m else 0
        checkpoints = sorted(output_path.glob("checkpoint-*"), key=_checkpoint_num)
        if checkpoints:
            resume_from = str(checkpoints[-1])
            logger.info(f"체크포인트에서 재개: {resume_from}")
        else:
            logger.warning("체크포인트가 없습니다. 처음부터 학습합니다.")

    result = trainer.train(resume_from_checkpoint=resume_from)

    # 8. 학습 결과 저장
    logger.info("=" * 60)
    logger.info("Step 6: 모델 저장")
    logger.info("=" * 60)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    logger.info(f"학습 완료! 결과: {result}")
    logger.info(f"모델 저장 경로: {output_dir}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Gemma 4 Korean SFT Training")
    parser.add_argument(
        "--config", required=True, help="학습 설정 YAML 파일 경로"
    )
    parser.add_argument(
        "--resume", action="store_true", help="마지막 체크포인트에서 재개"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
