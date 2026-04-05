#!/bin/bash
# RunPod H100 환경 설정 스크립트
# 사용법: bash setup_runpod.sh
set -e

echo "============================================"
echo "Gemma 4 Korean SFT - RunPod 환경 설정"
echo "============================================"

# root 권한 확인
if [ "$(id -u)" -ne 0 ]; then
    echo "경고: root 권한이 아닙니다. apt-get 명령이 실패할 수 있습니다."
    echo "  sudo bash setup_runpod.sh 로 실행하세요."
fi

# 1. 시스템 패키지 업데이트
echo "[1/6] 시스템 패키지 업데이트..."
apt-get update -qq && apt-get install -y -qq git wget 2>&1 | tail -3

# 2. pip 업그레이드
echo "[2/6] pip 업그레이드..."
pip install --upgrade pip > /dev/null 2>&1

# 3. 의존성 설치
echo "[3/6] Python 패키지 설치 (2-3분 소요)..."
pip install -r requirements.txt 2>&1 | tail -3

# 4. Flash Attention 2 설치 (H100 최적화)
echo "[4/6] Flash Attention 2 설치..."
pip install flash-attn --no-build-isolation 2>&1 | tail -3

# 5. HuggingFace 토큰 설정
echo "[5/6] HuggingFace 토큰 설정..."
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

if [ -z "$HF_TOKEN" ]; then
    echo ""
    echo "  HF_TOKEN이 설정되지 않았습니다."
    echo "  다음 중 하나를 실행하세요:"
    echo ""
    echo "  방법 1) .env 파일 생성:"
    echo "    cp .env.example .env"
    echo "    nano .env  # HF_TOKEN 값 입력"
    echo ""
    echo "  방법 2) 환경변수 직접 설정:"
    echo "    export HF_TOKEN=hf_your_token_here"
    echo ""
    echo "  방법 3) huggingface-cli 로그인:"
    echo "    huggingface-cli login"
    echo ""
else
    huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential
    echo "  HuggingFace 로그인 완료!"
fi

# 6. GPU 확인
echo "[6/6] GPU 확인..."
python3 -c "
import torch
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_mem / 1024**3
    print(f'  GPU: {gpu} ({mem:.0f}GB)')
    print(f'  CUDA: {torch.version.cuda}')
    print(f'  PyTorch: {torch.__version__}')
    print(f'  bf16 지원: {torch.cuda.is_bf16_supported()}')
else:
    print('  경고: GPU가 감지되지 않았습니다!')
"

echo ""
echo "============================================"
echo "설정 완료! 다음 단계:"
echo ""
echo "  Phase 1 (빠른 검증, ~2시간, ~\$7):"
echo "    python scripts/train.py --config configs/phase1_quick.yaml"
echo ""
echo "  Phase 2 (본격 학습, ~12-48시간):"
echo "    python scripts/train.py --config configs/phase2_e4b_full.yaml"
echo ""
echo "  학습 중단 후 재개:"
echo "    python scripts/train.py --config configs/phase1_quick.yaml --resume"
echo "============================================"
