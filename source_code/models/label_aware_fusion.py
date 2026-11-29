"""
模块二：标签级动态融合（最小验证版本）
Label-Aware Dynamic Fusion - Minimal Validation Version

核心思想：为每个情感标签学习不同的模态权重
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelAwareFusionMinimal(nn.Module):
    """
    最小验证版本：只加一个可学习的权重矩阵

    参数：
        num_labels: 标签数量（MOSEI为6）

    输出：
        融合后的logits [B, num_labels]
        权重矩阵（用于可视化）[B, num_labels, 3]
    """
    def __init__(self, num_labels=6):
        super(LabelAwareFusionMinimal, self).__init__()
        self.num_labels = num_labels

        # 核心参数：每个标签对T/A/V的权重 [num_labels, 3]
        # 初始化为均匀权重（log空间）
        self.label_modality_weights = nn.Parameter(
            torch.zeros(num_labels, 3)  # 零初始化 → softmax后为均匀分布
        )

        # 可选：基于情感心理学的先验初始化
        self._initialize_with_prior()

    def _initialize_with_prior(self):
        """
        基于情感心理学先验初始化权重
        [Happy, Sad, Angry, Surprise, Disgust, Fear] × [Text, Audio, Visual]
        """
        # 先验知识：不同情感对模态的依赖
        prior_weights = torch.tensor([
            [0.3, 0.3, 0.4],  # Happy: 视觉主导（笑容明显）
            [0.4, 0.4, 0.2],  # Sad: 文本+音频（语气低沉）
            [0.3, 0.5, 0.2],  # Angry: 音频主导（声音响亮）
            [0.2, 0.3, 0.5],  # Surprise: 视觉主导（表情夸张）
            [0.4, 0.2, 0.4],  # Disgust: 文本+视觉
            [0.3, 0.4, 0.3],  # Fear: 音频重要（颤抖的声音）
        ], dtype=torch.float32)

        # 转换到logit空间（避免数值问题）
        self.label_modality_weights.data = torch.log(prior_weights + 1e-8)

    def forward(self, text_logits, audio_logits, visual_logits):
        """
        前向传播

        参数:
            text_logits: [B, num_labels] 文本模态的logits
            audio_logits: [B, num_labels] 音频模态的logits
            visual_logits: [B, num_labels] 视觉模态的logits

        返回:
            fused_logits: [B, num_labels] 融合后的logits
            weights: [B, num_labels, 3] 每个样本每个标签的权重（用于可视化）
        """
        batch_size = text_logits.size(0)

        # 堆叠三个模态的logits: [B, num_labels, 3]
        all_logits = torch.stack([text_logits, audio_logits, visual_logits], dim=-1)

        # 对每个标签应用不同的权重
        # softmax得到归一化权重: [num_labels, 3]
        weights = F.softmax(self.label_modality_weights, dim=-1)

        # 广播weights到batch维度: [1, num_labels, 3] → [B, num_labels, 3]
        weights_expanded = weights.unsqueeze(0).expand(batch_size, -1, -1)

        # 加权融合: [B, num_labels, 3] * [B, num_labels, 3] → [B, num_labels]
        fused_logits = (all_logits * weights_expanded).sum(dim=-1)

        return fused_logits, weights_expanded

    def get_label_weights(self):
        """
        获取学到的标签权重（用于可视化）

        返回:
            weights: [num_labels, 3] numpy数组
        """
        weights = F.softmax(self.label_modality_weights, dim=-1)
        return weights.detach().cpu().numpy()

    def print_weights(self, label_names=None):
        """
        打印每个标签学到的权重
        """
        if label_names is None:
            label_names = ['Happy', 'Sad', 'Angry', 'Surprise', 'Disgust', 'Fear']

        weights = self.get_label_weights()
        print("\n" + "="*60)
        print("Learned Label-Modality Weights:")
        print("="*60)
        print(f"{'Label':<12} {'Text':<12} {'Audio':<12} {'Visual':<12}")
        print("-"*60)
        for i, name in enumerate(label_names):
            print(f"{name:<12} {weights[i, 0]:.4f}       {weights[i, 1]:.4f}       {weights[i, 2]:.4f}")
        print("="*60 + "\n")
