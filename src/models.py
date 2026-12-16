
import torch
import torch.nn as nn
from torchvision import models


NUM_CLASSES = 9


def build_resnet50(num_classes=NUM_CLASSES, pretrained=True):
    """
    Build a ResNet50 model for nine-class skin lesion classification.

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to load ImageNet-pretrained weights.

    Returns:
        ResNet50 model with a replaced classification head.
    """

    weights = (
        models.ResNet50_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.resnet50(weights=weights)

    # Replace the original 1000-class classification layer.
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


def build_vit_b16(num_classes=NUM_CLASSES, pretrained=True):
    """
    Build a Vision Transformer B/16 for nine-class skin lesion classification.

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to load ImageNet-pretrained weights.

    Returns:
        ViT-B/16 model with a replaced classification head.
    """

    weights = (
        models.ViT_B_16_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.vit_b_16(weights=weights)

    # Replace the original 1000-class classification layer.
    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, num_classes)

    return model


def get_model(model_name, num_classes=NUM_CLASSES, pretrained=True):
    """
    Return a model based on its name.

    Supported models:
        - resnet50
        - vit_b_16
    """

    model_name = model_name.lower()

    if model_name == "resnet50":
        return build_resnet50(num_classes, pretrained)

    elif model_name == "vit_b_16":
        return build_vit_b16(num_classes, pretrained)

    else:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            "Choose 'resnet50' or 'vit_b_16'."
        )
