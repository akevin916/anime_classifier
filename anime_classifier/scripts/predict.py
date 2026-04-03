import argparse
import pathlib
from typing import List

import timm
import torch
from PIL import Image
from torchvision import transforms


def build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def load_model(checkpoint_path: pathlib.Path, model_name: str, image_size: int):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    classes: List[str] = ckpt["classes"]
    num_classes = len(classes)

    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    transform = build_transform(image_size)
    return model, classes, transform


def predict_one(model, classes: List[str], transform, image_path: pathlib.Path):
    with Image.open(image_path) as img:
        img = img.convert("RGB")
    x = transform(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0]
        conf, idx = torch.max(prob, dim=0)

    return classes[idx.item()], conf.item()


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict anime character from a single image")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("outputs/checkpoints/best_model.pt"))
    parser.add_argument("--model-name", type=str, default="tf_efficientnet_b0_ns")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--image", type=pathlib.Path, required=True)
    args = parser.parse_args()

    model, classes, transform = load_model(args.checkpoint, args.model_name, args.image_size)
    label, conf = predict_one(model, classes, transform, args.image)
    print(f"prediction={label} confidence={conf:.4f}")


if __name__ == "__main__":
    main()
