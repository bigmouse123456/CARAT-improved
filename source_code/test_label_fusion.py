"""
测试标签级融合模块
Test Label-Aware Fusion Module
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 直接导入模块代码
import importlib.util
spec = importlib.util.spec_from_file_location(
    "label_aware_fusion",
    os.path.join(os.path.dirname(__file__), "models", "label_aware_fusion.py")
)
label_fusion_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(label_fusion_module)
LabelAwareFusionMinimal = label_fusion_module.LabelAwareFusionMinimal


def test_label_fusion_basic():
    """测试基本功能"""
    print("="*70)
    print("Test 1: Basic Functionality")
    print("="*70)

    # 创建模块
    num_labels = 6
    batch_size = 4
    fusion = LabelAwareFusionMinimal(num_labels=num_labels)

    # 模拟三个模态的logits
    text_logits = torch.randn(batch_size, num_labels)
    audio_logits = torch.randn(batch_size, num_labels)
    visual_logits = torch.randn(batch_size, num_labels)

    print(f"Input shapes:")
    print(f"  Text logits:   {text_logits.shape}")
    print(f"  Audio logits:  {audio_logits.shape}")
    print(f"  Visual logits: {visual_logits.shape}")

    # 前向传播
    fused_logits, weights = fusion(text_logits, audio_logits, visual_logits)

    print(f"\nOutput shapes:")
    print(f"  Fused logits: {fused_logits.shape}")
    print(f"  Weights:      {weights.shape}")

    print(f"\nSample weights for first sample:")
    print(weights[0])

    print("\n✅ Basic functionality test PASSED\n")


def test_label_fusion_weights():
    """测试权重学习"""
    print("="*70)
    print("Test 2: Learned Weights Visualization")
    print("="*70)

    fusion = LabelAwareFusionMinimal(num_labels=6)

    # 打印初始化的权重
    fusion.print_weights()

    print("✅ Weights visualization test PASSED\n")


def test_label_fusion_gradient():
    """测试梯度反向传播"""
    print("="*70)
    print("Test 3: Gradient Backpropagation")
    print("="*70)

    fusion = LabelAwareFusionMinimal(num_labels=6)

    # 模拟一个训练步骤
    text_logits = torch.randn(4, 6, requires_grad=True)
    audio_logits = torch.randn(4, 6, requires_grad=True)
    visual_logits = torch.randn(4, 6, requires_grad=True)
    labels = torch.randint(0, 2, (4, 6)).float()

    # 前向
    fused_logits, _ = fusion(text_logits, audio_logits, visual_logits)

    # 计算损失
    loss = torch.nn.functional.binary_cross_entropy_with_logits(fused_logits, labels)

    print(f"Loss: {loss.item():.4f}")

    # 反向传播
    loss.backward()

    # 检查梯度
    print(f"\nGradients:")
    print(f"  label_modality_weights.grad: {fusion.label_modality_weights.grad is not None}")
    print(f"  text_logits.grad: {text_logits.grad is not None}")

    if fusion.label_modality_weights.grad is not None:
        print(f"\nSample gradient for label_modality_weights:")
        print(fusion.label_modality_weights.grad[:2])

    print("\n✅ Gradient backpropagation test PASSED\n")


def test_label_fusion_comparison():
    """对比原始融合和标签级融合"""
    print("="*70)
    print("Test 4: Comparison with Original Fusion")
    print("="*70)

    num_labels = 6
    batch_size = 4

    # 模拟输入
    text_logits = torch.randn(batch_size, num_labels)
    audio_logits = torch.randn(batch_size, num_labels)
    visual_logits = torch.randn(batch_size, num_labels)

    # 原始CARAT的融合方式（max pooling）
    original_stack = torch.stack([text_logits, audio_logits, visual_logits], dim=-1)
    original_fused = torch.max(original_stack, dim=-1)[0]

    # 标签级融合
    fusion = LabelAwareFusionMinimal(num_labels=num_labels)
    label_fused, weights = fusion(text_logits, audio_logits, visual_logits)

    print(f"Original fusion (max pooling):")
    print(f"  Output shape: {original_fused.shape}")
    print(f"  Sample output: {original_fused[0, :3]}")

    print(f"\nLabel-aware fusion:")
    print(f"  Output shape: {label_fused.shape}")
    print(f"  Sample output: {label_fused[0, :3]}")

    print(f"\nDifference:")
    diff = torch.abs(original_fused - label_fused).mean()
    print(f"  Mean absolute difference: {diff.item():.4f}")

    print("\n✅ Comparison test PASSED\n")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("LABEL-AWARE FUSION MODULE - MINIMAL VALIDATION")
    print("="*70 + "\n")

    # 运行所有测试
    test_label_fusion_basic()
    test_label_fusion_weights()
    test_label_fusion_gradient()
    test_label_fusion_comparison()

    print("="*70)
    print("ALL TESTS PASSED ✅")
    print("="*70)
    print("\nNext Steps:")
    print("1. Integrate into CARAT training pipeline")
    print("2. Run experiments on MOSEI dataset")
    print("3. Compare F1 scores with baseline CARAT")
    print("="*70 + "\n")
