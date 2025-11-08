#### 已掌握知识点小结：

| 模块          | 内容简述                                       |
| ----------- | ------------------------------------------ |
| 图像表示与通道     | RGB / BGR / 灰度 ，像素归一化与标准化                  |
| 图像预处理       | resize、crop、滤波（高斯/均值/中值）、边缘检测（Canny/Sobel） |
| 数据增强        | 随机裁剪、翻转、颜色抖动、MixUp                         |
| 数据加载        | Dataset / DataLoader、批量化、shuffle           |
| 卷积神经网络（CNN） | 卷积/池化/激活/BN、CNN                            |
| 残差结构        | ResNet 系列                                  |
| Transformer | Transformer原理                              |
| 注意力机制       | Self-Attention、Multi-Head Attention        |
| 多尺度特征       | FPN（特征金字塔）                                 |
| 正则化与归一化     | Dropout、BatchNorm、LayerNorm                |
| 优化器 学习率     | 计算的代码和原理                                   |
| 可视化         | Tensorboard的使用                             |
| 神经网络的搭建     | 会搭建神经网络框架 并明白前向传播和梯度下降等框架训练格式              |


#### 未掌握知识点学习笔记
##### 1.VIT
###### 1.VIT基本情况
- ViT 把图像当作一系列 patch（类似“单词”）输入 Transformer，因此能直接利用 NLP 方向成熟的 Transformer 架构与训练技巧。
- 优点：全局上下文、架构统一、可扩展到很大模型。缺点：样本需求高（需要大量数据或强预训练）、局部归纳偏置弱（不天然有卷积的平移不变性）。
- vit核心步骤：
###### 2. ViT 的核心组成（逐步拆解）
2.1 Patch Embedding（分块＋线性投影）
- 将 H×W×C 的图像分成 N = (H / P)×(W / P) 个不重叠 patch（每个 patch 大小 P×P，通常 P=16 或 8）。
- 每个 patch 展平成向量（长度 = P×P×C），然后用一个线性层（或 2D 卷积 kernel=P, stride=P）投影到 D 维：  
    `z_0^i = Linear(patch_i)`，得到序列长度 N、每个 token 维度 D。
2.2 加入 Class token & Positional Encoding
1.  在序列最前面加入一个可学习的 `CLS` token（用于分类任务的聚合向量）。序列长度变为 N+1。
![[Pasted image 20251108162317.png]]


2.  加上位置编码（可学习或正弦/余弦），用于保留位置信息：`z_0 = [CLS; patch_embeddings] + pos_embed`
- ![[Pasted image 20251108162444.png]]
2.3 Transformer Encoder Stack
- 多层标准 Transformer Encoder（每层包含 Multi-Head Self-Attention (MHSA) + MLP block），通常带 LayerNorm 与残差连接（pre-norm 或 post-norm）。

![[Pasted image 20251108164237.png]]


###### 3.常见细则问题
1. **Patch size 的权衡**：
- P 小 → N 大 → 更细粒度信息，但 self-attention 复杂度 O(N^2) 爆炸。
- P 大 → 丢失局部细节，但计算/显存更友好。