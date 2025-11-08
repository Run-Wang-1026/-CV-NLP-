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




举具体例子：
## 🧩 2.1 Patch Embedding（图像分块 + 转成向量）

**1️⃣ 原图是什么样？**  
假设你有一张 224×224 的 RGB 图片。

- 高 = 224，宽 = 224，通道 = 3（R、G、B 三个颜色层）  
    也就是一个三维的输入：`224 × 224 × 3`
    

**2️⃣ 分块**  
我们把图片切成一个个小块（patch），比如每块是 16×16 像素。  
那整张图片可以切成：

N=(224/16)2=14×14=196 块 patchN = (224 / 16)^2 = 14 × 14 = 196 \text{ 块 patch}N=(224/16)2=14×14=196 块 patch

所以现在你得到 **196 个小块**。  
每个 patch 大小是 `16×16×3 = 768` 个数值。

**3️⃣ 展平 + 投影**  
每个 patch（16×16×3）拉平成一个向量长度 768。  
然后用一个 **线性层（Linear）** 把它变换成统一维度，比如 768 → 512。  
就像是“翻译”成 Transformer 能理解的语言。

最终：

> 你得到一个长度为 196 的序列（每个 patch 一个 token），每个 token 是一个 512 维的向量。

📦 可以类比为：

> 一篇文章有 196 个单词，每个单词用一个 512 维的词向量表示。

---

## 🎯 2.2 加入 Class Token & Positional Encoding

**1️⃣ Class Token 是什么？**  
在文字 Transformer（比如 BERT）中，我们会在句首放一个特殊的 `[CLS]` 标记，用来代表“整句话的意思”。

ViT 也学了这一招：

> 在所有 patch token 之前，加一个 “class token”，它最后会代表整张图片的含义，用来做分类。

现在序列长度变成：

N+1=196+1=197N + 1 = 196 + 1 = 197N+1=196+1=197

**2️⃣ 位置编码（Positional Encoding）**  
Transformer 本身不懂“顺序”概念，所以我们要告诉它：

> “第 1 个 patch 在左上角，第 2 个 patch 在右边，第 3 个 patch 在下面……”

于是我们加上 **位置编码**，让模型知道每个 patch 在图像中的位置。  
（可以是学习到的向量，也可以是固定的正弦函数）

最后得到：

z0=[CLS,patch1,patch2,...,patch196]+pos_embed

---

## ⚙️ 2.3 Transformer Encoder Stack（编码层）

这是 ViT 的“脑子”，也是它和传统 CNN 不同的地方。

每一层 Transformer Encoder 由两部分组成：

### （1）多头自注意力（Multi-Head Self-Attention）

这一步就是让每个 patch 去“看”其他 patch。  
比如：

> 一块草地 patch 可以看到旁边的天空 patch，从而知道自己可能在地面上。

多头（multi-head）意思是：

> 模型同时从不同角度（颜色、形状、边缘）来理解它们之间的关系。

结果：

- 每个 patch 得到一个“融合了全局信息”的新表示。
    

---

### （2）MLP（前馈全连接层）

每个 patch 经过注意力之后，还要经过一个小神经网络（MLP）来进一步变换信息。

每层结构通常是：

`x' = x + MSA(LayerNorm(x)) x  = x' + MLP(LayerNorm(x'))`

这表示：

- 先标准化（LayerNorm）
    
- 再做注意力或 MLP
    
- 最后加上原输入（残差连接），防止信息丢失
    

整个 ViT 通常有 12~24 层这样的 Transformer Encoder。

---

## 🧠 2.4 分类头（Classification Head）

Transformer 输出最后一层后，我们取出第一个 `[CLS]` token（它代表整张图片）。

然后把它丢给一个小的分类器：

`class_output = Linear(CLS_token)`

最后通过 `softmax` 输出预测的类别（比如：猫、狗、飞机等）。


代码学习：
```python
import torch
import torch.nn as nn

# ================================
# Vision Transformer (ViT) 简单版实现
# 每行均含详细中文注释
# ================================

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        # 使用卷积代替分块+线性投影：kernel_size=patch_size, stride=patch_size
        # 输出形状：[B, embed_dim, H/P, W/P]
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: [B, 3, H, W]
        x = self.proj(x)  # 投影为 patch embedding
        x = x.flatten(2)  # 把 H/P * W/P 两维展平
        x = x.transpose(1, 2)  # 调整维度为 [B, N, D]
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5  # 缩放系数（避免数值过大）

        # 三个线性层分别生成 Q, K, V
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape  # B: batch size, N: token数, D: 每个token的维度
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 计算自注意力：Q * K^T / sqrt(d)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        # 注意力加权求和
        out = attn @ v  # [B, heads, N, head_dim]
        out = out.transpose(1, 2).reshape(B, N, D)  # 合并多头
        out = self.proj(out)  # 输出线性层
        return out

class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        # 两层全连接 + GELU 激活
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x):
        # 残差结构：先加自注意力，再加 MLP
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12):
        super().__init__()

        # Patch Embedding 模块
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = (img_size // patch_size) ** 2

        # 可学习的分类token和位置编码
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        # Transformer 编码层堆叠
        self.blocks = nn.Sequential(*[
            Block(embed_dim, num_heads) for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)  # [B, N, D]

        # 添加CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat((cls_tokens, x), dim=1)  # [B, N+1, D]
        x = x + self.pos_embed  # 加上位置编码

        # 经过Transformer编码层
        x = self.blocks(x)

        # 取CLS token进行分类
        x = self.norm(x[:, 0])
        x = self.head(x)
        return x

# 测试模型是否可运行
if __name__ == "__main__":
    model = ViT(img_size=64, patch_size=8, embed_dim=128, depth=4, num_heads=4, num_classes=10)
    img = torch.randn(2, 3, 64, 64)  # 模拟两张图片
    out = model(img)
    print(out.shape)  # 输出应为 [2, 10]

```