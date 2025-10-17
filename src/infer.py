import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

# =============================
# 1️⃣ 模型加载部分
# =============================
def load_model(model_path, num_classes=4):
    """加载训练好的CNN模型"""
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    # 加载 checkpoint（而不是直接加载 state_dict）
    checkpoint = torch.load(model_path, map_location='cpu')
    # 判断是纯参数文件还是 checkpoint
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✅ 检测到 checkpoint 格式模型，已成功加载 model_state_dict")
    else:
        model.load_state_dict(checkpoint)
        print("✅ 检测到纯 state_dict 模型，已成功加载参数")

    model.eval()
    return model

# =============================
# 2️⃣ 图片预处理部分
# =============================
def preprocess_image(image_path):
    """读取并预处理输入图片"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                             [0.5, 0.5, 0.5])
    ])
    image = Image.open(image_path).convert('RGB')
    return transform(image).unsqueeze(0)  # 增加 batch 维度

# =============================
# 3️⃣ 模型预测部分
# =============================
def predict(model, image_tensor):
    """执行预测"""
    labels = ['可回收物', '有害垃圾', '厨余垃圾', '其他垃圾']
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
    return labels[predicted.item()]

# =============================
# 4️⃣ 主函数入口
# =============================
if __name__ == "__main__":
    image_path = r"D:\python文件\毕业设计-垃圾分类\pythonProject1\data\val\hazardous\cardboard9.jpg"  # 要识别的图片
    model_path = r"D:\python文件\毕业设计-垃圾分类\pythonProject1\checkpoints\best.pth"
    model = load_model(model_path)
    image_tensor = preprocess_image(image_path)
    result = predict(model, image_tensor)
    print(f"♻️ 识别结果：{result}")
