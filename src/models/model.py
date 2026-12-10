import torch
import torch.nn as nn
from src.models.positional_embedding import SinusoidalPositionalEmbedding, LearnablePositionalEmbedding


def temporal_kernel_sizes(sampling_rate):
    """
    Multi-scale temporal kernel sizes.
    Choose kernel sizes chosen based on sampling rate of the data.
    """
    presets = {160.0: (5, 7, 9, 13, 17, 21),
               250.0: (11, 15, 21, 25, 31, 39),
               500.0: (17, 21, 25, 43, 51, 63)}
    rate = float(sampling_rate)
    if rate not in presets:
        raise ValueError(f"Unsupported sampling rate {rate}; define an explicit temporal kernel preset")
    return presets[rate]


# Define the model architecture
class EEGTransformerModel(nn.Module):
    def __init__(self, input_channels=63, seq_len=1501, d_model=128, nhead=4, num_encoder_layers=3, num_classes=2, embedding_type='sinusoidal', conv_block_type='multi', sampling_rate=None, kernel_sizes=None, kernel_sampling_rate=None, dropout=0.1, dim_feedforward=128):
        """
        Class for the EEG Transformer model.

        Args:
            input_channels (int): Number of input channels (EEG channels).
            seq_len (int): Length of the time series (sequence length).
            d_model (int): Dimensionality of the transformer input and output.
            nhead (int): Number of attention heads in the transformer.
            num_encoder_layers (int): Number of encoder layers in the transformer.
            num_classes (int): Number of output classes for classification.
            embedding_type (str): Type of embedding to use. Options are 'sinusoidal', 'learnable', and 'none'.
            conv_block_type (str): Changes the temporal convolution part. (multi: combines multiple kernel sizes, single: all kernels are the same size [25])

        returns:
            model: EEGTransformerModel instance.
        """
        super(EEGTransformerModel, self).__init__()

        if sampling_rate is None:
            raise ValueError("sampling_rate is required to select temporal kernels")
        self.sampling_rate = float(sampling_rate)
        self.kernel_sampling_rate = self.sampling_rate if kernel_sampling_rate is None else float(kernel_sampling_rate)
        selected = temporal_kernel_sizes(self.kernel_sampling_rate) if conv_block_type == 'multi' else (25,)
        if kernel_sizes is not None and tuple(kernel_sizes) != selected:
            raise ValueError("kernel_sizes does not match the sampling-rate preset")
        self.kernel_sizes = selected

        # CNN for local feature extraction
        if conv_block_type == 'multi':
            self.conv = MultiKernelTemporalSpatial(
                input_channels=input_channels,
                kernel_sizes=self.kernel_sizes,
                total_time_channels=96,  # 16 ch per branch
                out_channels_after_spatial=128
            )
        elif conv_block_type == 'single':
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels=1, out_channels=64, kernel_size=(1, 25), padding=(0, 12)),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 128, kernel_size=(input_channels, 1), padding=(0, 0)),
                nn.BatchNorm2d(128),
                nn.ReLU()
            )

        # Linear projection to match Transformer input size
        self.proj = nn.Linear(128, d_model)

        # Add positional embedding
        # Choose embedding type
        if embedding_type == 'none':
            self.positional_embedding = lambda x: x  # no embedding
        elif embedding_type == 'sinusoidal':
            self.positional_embedding = SinusoidalPositionalEmbedding(seq_len, d_model)
        elif embedding_type == 'learnable':
            self.positional_embedding = LearnablePositionalEmbedding(seq_len, d_model)

        # TransformerEncoder block for temporal dependencies
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation="relu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Final classifier
        self.fc = nn.Linear(d_model, num_classes) #lowered from seq_length * d_model to d_model

    def forward(self, x):
        """
        Forward pass of the model.
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, input_channels, seq_len].
        Returns:
            torch.Tensor: Output logits of shape [batch_size, num_classes].
        """
        # CNN for feature extraction
        x = x.unsqueeze(1)  # → [batch, 1, 63, 1501]
        x = self.conv(x)  # → [batch, 128, 1, 1501]

        x = x.squeeze(2)  # remove channel dim → [batch, 128, 1501]

        # Permute for transformer: [seq_len, batch, feature_dim]
        x = x.permute(2, 0, 1)  # → [1501, batch, 128]

        # Linear projection to d_model
        x = self.proj(x)  # [seq_len, batch_size, d_model]

        # Add positional embedding
        x = self.positional_embedding(x)

        # TransformerEncoder
        x = self.transformer(x)  # [seq_len, batch_size, d_model]


        # Permute: [batch, seq_len, d_model]
        x = x.permute(1, 0, 2)
        # Mean pooling over time (seq_len)
        x = x.mean(dim=1)  # → [batch, d_model]

        # Final classification
        x = self.fc(x)  # → [batch, num_classes]

        return x


class ShallowConvNet(nn.Module):
    def __init__(self, input_channels=63, input_time_length=1501, num_classes=2):
        super().__init__()
        self.input_channels = input_channels  # <-- store it

        self.conv_time = nn.Conv2d(
            in_channels=1, out_channels=40,
            kernel_size=(1, 25), stride=1, padding=(0, 12), bias=False
        )

        self.conv_spat = nn.Conv2d(
            in_channels=40, out_channels=40,
            kernel_size=(input_channels, 1), stride=1, bias=False
        )

        self.batch_norm = nn.BatchNorm2d(40)
        self.pooling = nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15))

        self.classifier = nn.Linear(self._calculate_flatten_size(input_time_length), num_classes)

    def _calculate_flatten_size(self, input_time_length):
        with torch.no_grad():
            # use the actual configured channel count
            x = torch.zeros(1, 1, self.input_channels, input_time_length)
            x = self.conv_time(x)
            x = self.conv_spat(x)
            x = self.batch_norm(x)
            x = x ** 2
            x = self.pooling(x)
            x = torch.log(torch.clamp(x, min=1e-6))
            x = x.view(1, -1)
            return x.shape[1]

    def forward(self, x):
        x = x.unsqueeze(1)  # [B, 1, C, T]
        x = self.conv_time(x)
        x = self.conv_spat(x)
        x = self.batch_norm(x)
        x = x ** 2
        x = self.pooling(x)
        x = torch.log(torch.clamp(x, min=1e-6))
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class MultiKernelTemporalSpatial(nn.Module):
    """
    Convolutional block for the main model.
    Temporal covolution has multiple kernel with different sizes. Spatial convolution is unchanged.
    """
    def __init__(self, input_channels=63, kernel_sizes=(17, 21, 25, 43, 51, 63),
                 total_time_channels=96, out_channels_after_spatial=128):
        super().__init__()
        assert total_time_channels % len(kernel_sizes) == 0, \
            "total_time_channels must be divisible by number of kernel sizes"
        branch_out = total_time_channels // len(kernel_sizes)
        # parallel temporal convs with same-length time via padding
        self.temporal_branches = nn.ModuleList([
            nn.Conv2d(1, branch_out, kernel_size=(1, k), stride=1, padding=(0, k//2), bias=False)
            for k in kernel_sizes
        ])
        self.bn_time = nn.BatchNorm2d(total_time_channels)
        self.act_time = nn.ReLU(inplace=True)

        # spatial conv collapses electrodes C -> 1 and expands channels to 128 (to match your model)
        self.conv_spat = nn.Conv2d(
            in_channels=total_time_channels,
            out_channels=out_channels_after_spatial,
            kernel_size=(input_channels, 1),
            stride=1,
            bias=False
        )
        self.bn_spat = nn.BatchNorm2d(out_channels_after_spatial)
        self.act_spat = nn.ReLU(inplace=True)

    def forward(self, x):  # x: [B, 1, C, T]
        feats = [b(x) for b in self.temporal_branches]      # each: [B, branch_out, C, T]
        x = torch.cat(feats, dim=1)                         # [B, total_time_channels, C, T]
        x = self.act_time(self.bn_time(x))
        x = self.conv_spat(x)                               # [B, 128, 1, T]
        x = self.act_spat(self.bn_spat(x))
        return x
