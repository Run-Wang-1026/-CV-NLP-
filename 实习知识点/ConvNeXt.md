|结构|ViT Block|ConvNeXt Block|
|---|---|---|
|主体层|Multi-Head Self-Attention|Depthwise Conv(7×7)|
|归一化|LayerNorm（LN）|LayerNorm（LN）|
|激活|GELU|GELU|
|MLP部分|Linear→GELU→Linear|Linear→GELU→Linear（同结构）|
|残差连接|有|有|
|随机深度|DropPath|DropPath|
|缩放系数|无|LayerScale（γ）|
ConvNeXt 把 “Attention 部分” 换成了 “Depthwise Conv(7×7)”，  
其它的东西几乎都一样：LN、MLP、残差、DropPath 都保留。

输入特征 x  (B, C, H, W)
 ↓
1️⃣ 7×7 depthwise conv   （每个通道自己卷积，不混通道）
 ↓
2️⃣ LayerNorm  （对每个通道归一化）
 ↓
3️⃣ 两层全连接（Pointwise Conv 相当于 1×1 卷积）：
    Linear(C → 4C) → GELU → Linear(4C → C)
 ↓
4️⃣ 输出 × γ（缩放系数，可训练）+ 残差(x)
