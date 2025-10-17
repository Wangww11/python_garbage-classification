# src/export.py — 导出为 ONNX / TorchScript
import torch
from src.model import build_model


def export_torchscript(ckpt_path, out_path='model_ts.pt'):
    device = torch.device('cpu')
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(len(ckpt['classes']), pretrained=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    example = torch.randn(1, 3, 224, 224)
    traced = torch.jit.trace(model, example)
    traced.save(out_path)
    print('Saved TorchScript to', out_path)


def export_onnx(ckpt_path, out_path='model.onnx'):
    device = torch.device('cpu')
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(len(ckpt['classes']), pretrained=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    example = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, example, out_path, opset_version=11, input_names=['input'], output_names=['output'])
    print('Saved ONNX to', out_path)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--format', choices=['onnx','ts'], default='onnx')
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    if args.format == 'onnx':
        export_onnx(args.ckpt, args.out or 'model.onnx')
    else:
        export_torchscript(args.ckpt, args.out or 'model_ts.pt')