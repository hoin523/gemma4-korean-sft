"""
config 로딩 및 검증 테스트.
잘못된 설정이 학습 시작 전에 잡히는지 확인.
"""

import pytest
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))


def load_config(config_path: str) -> dict:
    """YAML 설정 파일 로드 및 검증 (train.py와 동일 로직, 독립 실행용)"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    required_keys = ["model", "training", "datasets"]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"설정 파일에 필수 키가 없습니다: '{key}'")

    if "name" not in config["model"]:
        raise ValueError("설정 파일에 'model.name'이 필요합니다.")

    if not config["datasets"]:
        raise ValueError("설정 파일에 최소 1개의 데이터셋이 필요합니다.")

    # 데이터셋 format 값 검증
    valid_formats = {"usr_bot", "instruction_output", "prompt_answer", "body_answer", "conversation", "title_text"}
    for ds_cfg in config["datasets"]:
        fmt = ds_cfg.get("format", "")
        if fmt not in valid_formats:
            raise ValueError(
                f"데이터셋 '{ds_cfg.get('name', '?')}'의 format '{fmt}'이 유효하지 않습니다."
            )

    return config


def _write_config(config_dict: dict) -> str:
    """임시 YAML 파일 생성"""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.dump(config_dict, tmp, allow_unicode=True)
    tmp.close()
    return tmp.name


class TestLoadConfig:
    """설정 파일 로딩 및 검증"""

    def test_valid_config(self):
        config = _write_config({
            "model": {"name": "google/gemma-4-e2b-it"},
            "training": {"output_dir": "/tmp/test"},
            "datasets": [{"name": "test/ds", "format": "usr_bot"}],
        })
        result = load_config(config)
        assert result["model"]["name"] == "google/gemma-4-e2b-it"

    def test_missing_model_key(self):
        config = _write_config({
            "training": {"output_dir": "/tmp/test"},
            "datasets": [{"name": "test/ds", "format": "usr_bot"}],
        })
        with pytest.raises(ValueError, match="model"):
            load_config(config)

    def test_missing_training_key(self):
        config = _write_config({
            "model": {"name": "test-model"},
            "datasets": [{"name": "test/ds", "format": "usr_bot"}],
        })
        with pytest.raises(ValueError, match="training"):
            load_config(config)

    def test_missing_datasets_key(self):
        config = _write_config({
            "model": {"name": "test-model"},
            "training": {"output_dir": "/tmp/test"},
        })
        with pytest.raises(ValueError, match="datasets"):
            load_config(config)

    def test_empty_datasets(self):
        config = _write_config({
            "model": {"name": "test-model"},
            "training": {"output_dir": "/tmp/test"},
            "datasets": [],
        })
        with pytest.raises(ValueError, match="최소 1개"):
            load_config(config)

    def test_missing_model_name(self):
        config = _write_config({
            "model": {"torch_dtype": "bfloat16"},
            "training": {"output_dir": "/tmp/test"},
            "datasets": [{"name": "test/ds", "format": "usr_bot"}],
        })
        with pytest.raises(ValueError, match="model.name"):
            load_config(config)

    def test_invalid_format(self):
        config = _write_config({
            "model": {"name": "test-model"},
            "training": {"output_dir": "/tmp/test"},
            "datasets": [{"name": "test/ds", "format": "user_bot"}],  # 오타: user_bot -> usr_bot
        })
        with pytest.raises(ValueError, match="유효하지 않습니다"):
            load_config(config)

    def test_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")

    def test_phase1_config_loads(self):
        """실제 phase1 config 파일이 로드되는지 확인"""
        config_path = Path(__file__).parent.parent / "configs" / "phase1_quick.yaml"
        if config_path.exists():
            result = load_config(str(config_path))
            assert "gemma" in result["model"]["name"].lower()
            assert len(result["datasets"]) > 0

    def test_phase2_config_loads(self):
        """실제 phase2 config 파일이 로드되는지 확인"""
        config_path = Path(__file__).parent.parent / "configs" / "phase2_e4b_full.yaml"
        if config_path.exists():
            result = load_config(str(config_path))
            assert "gemma" in result["model"]["name"].lower()
            assert result["training"]["packing"] is False
