import os
import torch
import torch.nn as nn
from flask import Flask, request, render_template, jsonify
from torchvision import models, transforms
from PIL import Image

# Flask 初始化
app = Flask(__name__, static_folder="../web", template_folder="../web")

# =============================
# 1️⃣ 加载模型
# =============================
MODEL_PATH = r"D:\python文件\毕业设计-垃圾分类\pythonProject1\checkpoints\best.pth"


def load_model(model_path, num_classes=4):
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    checkpoint = torch.load(model_path, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✅ 检测到 checkpoint 格式模型")
    else:
        model.load_state_dict(checkpoint)
        print("✅ 检测到纯 state_dict 格式模型")
    model.eval()
    return model


model = load_model(MODEL_PATH)
labels = ['可回收物', '有害垃圾', '厨余垃圾', '其他垃圾']


# =============================
# 2️⃣ 图片预处理
# =============================
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                             [0.5, 0.5, 0.5])
    ])
    image = image.convert('RGB')
    return transform(image).unsqueeze(0)


# =============================
# 3️⃣ 路由
# =============================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': '未选择文件'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '文件名为空'})

    try:
        image = Image.open(file.stream)
        tensor = preprocess_image(image)
        with torch.no_grad():
            output = model(tensor)
            _, pred = torch.max(output, 1)
            label = labels[pred.item()]
        return jsonify({'result': label})
    except Exception as e:
        return jsonify({'error': str(e)})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
