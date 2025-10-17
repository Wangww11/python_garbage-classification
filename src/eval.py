# src/eval.py — 评估（混淆矩阵、分类报告）
import torch
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from src.data import get_dataloaders
from src.model import build_model

def evaluate(checkpoint_path, val_dir, batch_size=32):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 加载验证集
    _, val_loader, classes = get_dataloaders('', val_dir, batch_size)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(len(checkpoint['classes']), pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(1).cpu().numpy()
            y_pred.extend(list(preds))
            y_true.extend(list(labels.numpy()))
    print(classification_report(y_true, y_pred, target_names=checkpoint['classes']))
    print('Confusion matrix:')
    print(confusion_matrix(y_true, y_pred))
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--val_dir', required=True)
    args = parser.parse_args()
    evaluate(args.ckpt, args.val_dir)