# src/train.py — 训练脚本（含验证与保存）
import os
import torch
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
from data import get_dataloaders
from model import build_model
def train( train_dir, val_dir, epochs=10, batch_size=32, lr=1e-4, out_dir='checkpoints'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader, classes = get_dataloaders(train_dir, val_dir, batch_size)
    model = build_model(len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    os.makedirs(out_dir, exist_ok=True)
    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
            imgs = imgs.to(device)
            labels = labels.to(device)


            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        scheduler.step()
        epoch_loss = running_loss / (len(train_loader.dataset))
        val_acc = validate(model, val_loader, device)
        print(f"Epoch {epoch+1}: loss {epoch_loss:.4f}, val_acc {val_acc:.4f}")
        # 保存最优模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'model_state_dict': model.state_dict(), 'classes': classes}, os.path.join(out_dir, 'best.pth'))
    print('Training finished. Best val acc:', best_acc)
def validate(model, val_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', required=True)
    parser.add_argument('--val_dir', required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    train(args.train_dir, args.val_dir, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)