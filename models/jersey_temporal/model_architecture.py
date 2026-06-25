"""
Temporal Jersey Number Recognition Model Architecture

This file contains the model architecture for jersey number recognition
using EfficientNet backbone + LSTM temporal modeling.
"""

import torch
import torch.nn as nn
import timm


class TemporalJerseyRecognizer(nn.Module):
    """Temporal Jersey Number Recognition Model.

    Architecture:
    1. CNN backbone (EfficientNet) extracts features from each frame
    2. LSTM processes temporal sequence
    3. Two separate heads predict tens and units digits

    Args:
        backbone (str): Name of timm backbone model. Default: 'efficientnet_b0'
        feature_dim (int): Dimension of projected features. Default: 256
        lstm_hidden (int): Hidden size of LSTM. Default: 128
        lstm_layers (int): Number of LSTM layers. Default: 2
        dropout (float): Dropout probability. Default: 0.3
    """

    def __init__(self, backbone='efficientnet_b0', feature_dim=256,
                 lstm_hidden=128, lstm_layers=2, dropout=0.3):
        super(TemporalJerseyRecognizer, self).__init__()

        # 1. CNN Backbone - extract features from individual frames
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)
        backbone_features = self.backbone.num_features

        # Feature projection
        self.feature_projection = nn.Sequential(
            nn.Linear(backbone_features, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 2. Temporal modeling with LSTM
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )

        lstm_output_dim = lstm_hidden * 2  # Bidirectional

        # 3. Two-digit prediction heads
        # Tens digit classifier (0-9)
        self.tens_head = nn.Sequential(
            nn.Linear(lstm_output_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 10)
        )

        # Units digit classifier (0-9)
        self.units_head = nn.Sequential(
            nn.Linear(lstm_output_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        """
        Forward pass through the model.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, C, H, W)

        Returns:
            tuple: (tens_logits, units_logits)
                - tens_logits (torch.Tensor): Logits for tens digit, shape (batch_size, 10)
                - units_logits (torch.Tensor): Logits for units digit, shape (batch_size, 10)
        """
        batch_size, seq_len, C, H, W = x.shape

        # Reshape to process all frames through CNN
        x = x.view(batch_size * seq_len, C, H, W)

        # Extract features with CNN backbone
        features = self.backbone(x)

        # Project features
        features = self.feature_projection(features)

        # Reshape back to sequence
        features = features.view(batch_size, seq_len, -1)

        # Process temporal sequence with LSTM
        lstm_out, (hidden, cell) = self.lstm(features)

        # Use the last output for classification
        final_features = lstm_out[:, -1, :]

        # Predict tens and units digits
        tens_logits = self.tens_head(final_features)
        units_logits = self.units_head(final_features)

        return tens_logits, units_logits

    def predict_jersey_number(self, x):
        """
        Predict the complete jersey number from input sequence.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, C, H, W)

        Returns:
            tuple: (jersey_number, tens_pred, units_pred)
                - jersey_number (torch.Tensor): Predicted jersey numbers, shape (batch_size,)
                - tens_pred (torch.Tensor): Predicted tens digits, shape (batch_size,)
                - units_pred (torch.Tensor): Predicted units digits, shape (batch_size,)
        """
        tens_logits, units_logits = self.forward(x)
        tens_pred = torch.argmax(tens_logits, dim=1)
        units_pred = torch.argmax(units_logits, dim=1)
        jersey_number = tens_pred * 10 + units_pred
        return jersey_number, tens_pred, units_pred


def load_model(checkpoint_path, device='cpu'):
    """
    Load a trained model from checkpoint.

    Args:
        checkpoint_path (str): Path to model checkpoint (.pth file)
        device (str): Device to load model on. Default: 'cpu'

    Returns:
        TemporalJerseyRecognizer: Loaded model in eval mode
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get config from checkpoint if available
    if 'config' in checkpoint:
        config = checkpoint['config']
        model = TemporalJerseyRecognizer(
            backbone=config.get('backbone', 'efficientnet_b0'),
            feature_dim=config.get('feature_dim', 256),
            lstm_hidden=config.get('lstm_hidden', 128),
            lstm_layers=config.get('lstm_layers', 2),
            dropout=config.get('dropout', 0.3)
        )
    else:
        # Use default config
        model = TemporalJerseyRecognizer()

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    return model


if __name__ == '__main__':
    # Test model instantiation
    model = TemporalJerseyRecognizer()
    print("Model created successfully!")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    dummy_input = torch.randn(2, 8, 3, 128, 128)
    tens_out, units_out = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Tens output shape: {tens_out.shape}")
    print(f"Units output shape: {units_out.shape}")

    # Test prediction
    jersey_num, tens, units = model.predict_jersey_number(dummy_input)
    print(f"Predicted jersey numbers: {jersey_num}")
