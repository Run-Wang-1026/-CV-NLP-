## Gradio

**目标**：把训练好的模型封装成可交互的网页 Demo，用户上传图片即可预测。

**工具**：Gradio（Python Web 前端）

**原理**：

- 启动一个 Web 服务
    
- 上传图片 → 后端预处理 → 模型推理 → 前端显示结果
    

```PYTHON
import gradio as gr
import torch
from torchvision import models, transforms
from PIL import Image

# 1. 加载模型
model = models.convnext_tiny(pretrained=True)
model.eval()

# 2. 推理函数
def predict(img):
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    x = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    pred = logits.argmax(dim=1).item()
    return pred

# 3. Gradio 界面
gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=5)
).launch()

```