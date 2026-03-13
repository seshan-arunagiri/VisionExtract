import torch
import torch.nn as nn

try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False
    print("⚠️ segmentation_models_pytorch not installed")


def get_model(encoder="resnet34", pretrained=True):
    model = smp.Unet(
        encoder_name    = encoder,
        encoder_weights = "imagenet" if pretrained else None,
        in_channels     = 3,
        classes         = 1,
        activation      = None
    )
    return model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")

    model = get_model(encoder="resnet34", pretrained=True).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Model created successfully")
    print(f"✅ Total parameters: {total_params:,}")

    dummy = torch.randn(2, 3, 256, 256).to(device)
    out   = model(dummy)
    print(f"✅ Input shape : {dummy.shape}")
    print(f"✅ Output shape: {out.shape}")
    print(f"🎉 Pretrained ResNet34-UNet ready!")