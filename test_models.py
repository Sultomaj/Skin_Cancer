
import torch
from src.models import get_model


def test_model(model_name):
    print(f"\nTesting {model_name}...")

    model = get_model(model_name, pretrained=True)
    model.eval()

    # Simulate a batch of 32 RGB images.
    dummy_input = torch.randn(32, 3, 224, 224)

    with torch.no_grad():
        output = model(dummy_input)

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Number of parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    assert output.shape == (32, 9)

    print(f"{model_name} passed!")


if __name__ == "__main__":
    test_model("resnet50")
    test_model("vit_b_16")

    print("\nAll model checks passed!")
