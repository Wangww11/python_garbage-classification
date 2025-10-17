# 数据加载与增强
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

def get_transforms(img_size=224):
    train_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return train_transforms, val_transforms




def get_dataloaders(train_dir, val_dir, batch_size=32, img_size=224, num_workers=4):
    train_t, val_t = get_transforms(img_size)
    train_dataset = datasets.ImageFolder(train_dir, transform=train_t)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, train_dataset.classes