#!/bin/bash

# 在GPU 2上运行模块二的最小测试
# Run Module 2 minimal test on GPU 2

echo "=================================================="
echo "Module 2 Minimal Validation Test on GPU 2"
echo "=================================================="

# 设置使用GPU 2
export CUDA_VISIBLE_DEVICES=2

# 检查GPU状态
echo -e "\n[1/3] Checking GPU 2 status..."
nvidia-smi --id=2

# 运行单元测试
echo -e "\n[2/3] Running unit tests..."
cd /home/lyz/CARAT_baseline_reproduction/official_code
python test_label_fusion.py

# 检查测试结果
if [ $? -eq 0 ]; then
    echo -e "\n✅ Unit tests PASSED!"
else
    echo -e "\n❌ Unit tests FAILED!"
    exit 1
fi

# 显示创建的文件
echo -e "\n[3/3] Checking created files..."
ls -lh models/label_aware_fusion.py
ls -lh models/models_with_label_fusion.py

echo -e "\n=================================================="
echo "Module 2 minimal test completed successfully!"
echo "=================================================="
echo -e "\nNext steps:"
echo "1. Integrate into CARAT training"
echo "2. Run baseline vs. +Module2 experiments"
echo "3. Compare F1 scores"
echo "=================================================="
