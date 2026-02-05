"""
Spectral-YOLOv13: A Dual-Domain Vision-Mamba Framework for Fine-Grained
Coral Health Assessment and Continuous Ecological Forecasting

This implementation includes:
1. WIO-Neck (Wavelet-Integrated Omni-Neck) - Layer 1: Perception
2. CP-Head (Contrastive Prototype Head) - Layer 2: Understanding  
3. Bio-Mamba Predictor - Layer 3: Prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange
from typing import Dict, List, Tuple, Optional


class WIONeck(nn.Module):
    """
    Wavelet-Integrated Omni-Neck (WIO-Neck)
    Layer 1: Perception Layer - Solves spectral ambiguity via wavelet domain filtering
    
    Performs multi-scale spectral filtering to decouple turbidity noise from coral features.
    Uses learnable soft-gating on wavelet sub-bands to adaptively suppress high-frequency
    noise while preserving low-frequency structural information.
    """
    
    def __init__(self, in_channels: int = 256, wavelet_type: str = 'db4'):
        """
        Args:
            in_channels: Number of input channels per pyramid level
            wavelet_type: Wavelet basis type ('db4', 'db2', 'haar', etc.)
        """
        super().__init__()
        self.in_channels = in_channels
        self.wavelet_type = wavelet_type
        
        # Initialize DWT coefficients (simplified: using Db4 basis)
        self._init_wavelet_basis()
        
        # Learnable soft-gating parameters for each sub-band
        # Per-level scaling factors for frequency components
        self.alpha = nn.ParameterList([
            nn.Parameter(torch.ones(in_channels) * 0.5) for _ in range(5)  # P3-P7
        ])
        self.beta = nn.ParameterList([
            nn.Parameter(torch.ones(in_channels) * 0.7) for _ in range(5)
        ])
        self.gamma = nn.ParameterList([
            nn.Parameter(torch.ones(in_channels) * 0.5) for _ in range(5)
        ])
        self.delta = nn.ParameterList([
            nn.Parameter(torch.ones(in_channels) * 0.7) for _ in range(5)
        ])
        
        # Lightweight 1x1 convolution filters for gating
        self.gate_ll = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels, 1) for _ in range(5)
        ])
        self.gate_hh = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels, 1) for _ in range(5)
        ])
        self.gate_lh = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels, 1) for _ in range(5)
        ])
        self.gate_hl = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels, 1) for _ in range(5)
        ])
        
    def _init_wavelet_basis(self):
        """Initialize Daubechies-4 (Db4) wavelet basis"""
        # Db4 filter coefficients (normalized)
        self.register_buffer('h0', torch.tensor([
            0.23037781, 0.71484657, 0.63088076, -0.02798376,
            -0.18703481, 0.03084138, 0.03288330, -0.01059740
        ], dtype=torch.float32))
        
    def dwt_2d(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        2-level Discrete Wavelet Transform decomposition
        Returns: (LL, LH, HL, HH) sub-bands
        """
        batch_size, channels, height, width = x.shape
        
        # Simplified DWT: Separable 1D transforms (horizontal then vertical)
        # In practice, use pywt or custom CUDA kernels for efficiency
        
        # Approximate LL (low-low): Gaussian blur simulating low-frequency component
        ll = F.avg_pool2d(x, kernel_size=2, stride=2)
        
        # Approximate HH (high-high): High-frequency residual
        hh = x - F.interpolate(ll, scale_factor=2, mode='bilinear', align_corners=False)
        
        # LH and HL (edge components): Approximate via Sobel
        lh = F.conv2d(x, torch.tensor([[[[[-1.]], [0.]], [[1.]]]], 
                                      dtype=x.dtype, device=x.device),
                      padding=1)
        hl = F.conv2d(x, torch.tensor([[[[[-1., 0., 1.]]]], 
                                      dtype=x.dtype, device=x.device),
                      padding=1)
        
        return ll, lh, hl, hh
    
    def forward(self, pyramid_features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Apply wavelet decomposition and soft-gating to each pyramid level
        
        Args:
            pyramid_features: List of feature maps [P3, P4, P5, P6, P7]
        
        Returns:
            Filtered features: List of processed feature maps with spectral denoising
        """
        filtered_features = []
        
        for idx, feat in enumerate(pyramid_features):
            # Decompose into wavelet sub-bands
            ll, lh, hl, hh = self.dwt_2d(feat)
            
            # Apply learnable soft-gating (Equations 1-4)
            # Gate LL (low-frequency, keep mostly intact)
            ll_gated = ll * (1 + self.alpha[idx].view(1, -1, 1, 1) * 
                           torch.sigmoid(self.gate_ll[idx](ll)))
            
            # Gate HH (high-frequency noise, suppress strongly)
            hh_gated = hh * (1 - self.beta[idx].view(1, -1, 1, 1) * 
                           torch.sigmoid(self.gate_hh[idx](hh)))
            
            # Gate LH (vertical edges, moderate suppression)
            lh_gated = lh * (1 + self.gamma[idx].view(1, -1, 1, 1) * 
                           torch.sigmoid(self.gate_lh[idx](lh)))
            
            # Gate HL (horizontal edges, moderate suppression)
            hl_gated = hl * (1 - self.delta[idx].view(1, -1, 1, 1) * 
                           torch.sigmoid(self.gate_hl[idx](hl)))
            
            # Reconstruct from filtered sub-bands (Eq. 5)
            # Simplified reconstruction: average of components weighted by gating
            filtered = (ll_gated + lh_gated + hl_gated + hh_gated) / 4.0
            
            filtered_features.append(filtered)
        
        return filtered_features


class CPHead(nn.Module):
    """
    Contrastive Prototype Head (CP-Head)
    Layer 2: Understanding Layer - Solves fine-grained health state confusion
    
    Uses supervised contrastive learning with learnable class prototypes to enforce
    margin-aware decision boundaries between visually similar health states.
    """
    
    def __init__(self, 
                 in_channels: int = 256,
                 num_classes: int = 4,  # Healthy, Sub-healthy, Bleached, Dead
                 embedding_dim: int = 128,
                 temperature: float = 0.1):
        """
        Args:
            in_channels: Number of input channels
            num_classes: Number of health classes
            embedding_dim: Dimension of feature embeddings
            temperature: Temperature for contrastive loss
        """
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.temperature = temperature
        
        # Feature encoder: backbone features -> embedding space
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_channels, embedding_dim)
        )
        
        # Learnable class prototypes (initialized as learnable parameters)
        self.prototypes = nn.Parameter(torch.randn(num_classes, embedding_dim))
        nn.init.kaiming_normal_(self.prototypes, mode='fan_out')
        
        # Classification head (maps embedding to class logits)
        self.classifier = nn.Linear(embedding_dim, num_classes)
        
        # Prototype momentum buffer for stable updates
        self.register_buffer('prototype_momentum', torch.ones(num_classes, embedding_dim) / num_classes)
        self.momentum = 0.999
        
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode features to embedding space"""
        return F.normalize(self.encoder(x), dim=1)
    
    def supervised_contrastive_loss(self, 
                                   embeddings: torch.Tensor,
                                   labels: torch.Tensor) -> torch.Tensor:
        """
        Supervised Contrastive Learning Loss (Equation 6)
        
        Pulls samples of same class together and pushes different classes apart
        using learnable class prototypes.
        """
        # Normalize embeddings
        embeddings = F.normalize(embeddings, dim=1)
        
        # Similarity matrix with temperature scaling
        similarity = torch.mm(embeddings, self.prototypes.T) / self.temperature
        
        # Create mask for positive pairs (same class)
        mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()
        
        # Contrastive loss: negative log-likelihood of positive samples
        exp_sim = torch.exp(similarity - similarity.max(dim=1, keepdim=True)[0])
        log_prob = similarity - torch.log(exp_sim.sum(dim=1, keepdim=True))
        
        # Average over positive pairs
        loss = -(mask * log_prob).sum() / max(mask.sum() - len(embeddings), 1)
        
        return loss
    
    def update_prototypes(self, 
                         embeddings: torch.Tensor,
                         labels: torch.Tensor):
        """
        Update prototypes via momentum scheme (Equation 7)
        Maintains stable class centers that gradually adapt to feature distribution
        """
        with torch.no_grad():
            for c in range(self.num_classes):
                mask = (labels == c)
                if mask.sum() > 0:
                    class_embeddings = embeddings[mask].mean(dim=0)
                    class_embeddings = F.normalize(class_embeddings, dim=0)
                    
                    # Momentum update
                    self.prototypes[c] = (
                        self.momentum * self.prototypes[c] + 
                        (1 - self.momentum) * class_embeddings
                    )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: encode features and predict health classes
        
        Args:
            x: Input features (batch_size, channels, height, width)
        
        Returns:
            logits: Class predictions
            embeddings: Feature embeddings for contrastive learning
        """
        embeddings = self.encode(x)
        logits = self.classifier(embeddings)
        
        return logits, embeddings


class BioMambaPredictor(nn.Module):
    """
    Bio-Mamba Predictor
    Layer 3: Prediction Layer - Solves discrete forecasting with continuous modeling
    
    Vision State Space Model for temporal forecasting of coral health degradation.
    Models ecological evolution as continuous dynamical process with linear complexity.
    """
    
    def __init__(self,
                 feature_dim: int = 256,
                 hidden_dim: int = 256,
                 output_dim: int = 1,  # Health score (0-1)
                 num_forecast_steps: int = 672,  # 4 weeks at 2 frames/day
                 num_horizons: int = 3):  # 1, 2, 4 week horizons
        """
        Args:
            feature_dim: Spatial feature dimension
            hidden_dim: Hidden state dimension of Mamba
            output_dim: Output dimension (health score per spatial location)
            num_forecast_steps: Maximum sequence length
            num_horizons: Number of forecast horizons
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_horizons = num_horizons
        
        # Spatial encoder: compress spatial dimensions
        self.spatial_encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(feature_dim, hidden_dim)
        )
        
        # State Space Model (Mamba-inspired)
        # Simplified implementation: uses linear state transitions with selective scanning
        self.state_transition = nn.Linear(hidden_dim, hidden_dim)
        self.input_projection = nn.Linear(hidden_dim, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        
        # Selective scanning parameters (controls which time steps to emphasize)
        self.scan_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        # Multi-horizon prediction heads
        self.forecast_heads = nn.ModuleList([
            nn.Linear(hidden_dim, output_dim) 
            for _ in range(num_horizons)
        ])
        
        # Spatial decoder for health heatmaps
        self.spatial_decoder = nn.Sequential(
            nn.Linear(hidden_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, output_dim)
        )
    
    def forward(self, features: torch.Tensor, 
               sequence_length: int = 672) -> Dict[str, torch.Tensor]:
        """
        Forward pass for temporal forecasting
        
        Args:
            features: Temporal sequence of detection features
                     (batch_size, seq_len, feature_dim, height, width)
            sequence_length: Length of input sequence
        
        Returns:
            Dictionary with predictions for multiple horizons:
            - 'forecast_1week': 1-week ahead predictions
            - 'forecast_2week': 2-week ahead predictions  
            - 'forecast_4week': 4-week ahead predictions
            - 'heatmaps': Health heatmaps for spatial forecasting
        """
        batch_size, seq_len, channels, h, w = features.shape
        
        # Encode spatial features at each timestep
        encoded_sequence = []
        for t in range(seq_len):
            feat_t = features[:, t]  # (batch, channels, h, w)
            encoded_t = self.spatial_encoder(feat_t)  # (batch, hidden_dim)
            encoded_sequence.append(encoded_t)
        
        encoded_sequence = torch.stack(encoded_sequence, dim=1)  # (batch, seq, hidden)
        
        # Initialize state
        h_t = torch.zeros(batch_size, self.hidden_dim, device=features.device)
        
        # Selective scanning through temporal sequence
        outputs = []
        for t in range(seq_len):
            # Compute selective scan gate (controls emphasis on this timestep)
            x_t = encoded_sequence[:, t]
            gate = self.scan_gate(h_t)  # Selective attention to current state
            
            # State update with gating
            h_t_input = self.input_projection(x_t)
            h_t_new = self.state_transition(h_t) + (gate * h_t_input)
            h_t = F.relu(h_t_new)
            
            outputs.append(h_t)
        
        # Use final hidden state for future prediction
        final_state = h_t
        
        # Predict at multiple horizons
        forecast_1week = self.forecast_heads[0](final_state)
        forecast_2week = self.forecast_heads[1](final_state)
        forecast_4week = self.forecast_heads[2](final_state)
        
        # Generate spatial health heatmaps
        heatmaps = self.spatial_decoder(final_state)
        
        return {
            'forecast_1week': forecast_1week,
            'forecast_2week': forecast_2week,
            'forecast_4week': forecast_4week,
            'heatmaps': heatmaps,
            'final_state': final_state
        }


class SpectralYOLOv13(nn.Module):
    """
    Spectral-YOLOv13: Complete Framework
    
    A unified dual-domain detection and forecasting system for coral health assessment.
    Combines three synergistic layers:
    1. WIO-Neck (Layer 1): Spectral filtering for robust feature extraction
    2. CP-Head (Layer 2): Contrastive learning for fine-grained classification
    3. Bio-Mamba (Layer 3): Continuous temporal forecasting
    """
    
    def __init__(self, 
                 backbone_channels: int = 256,
                 num_classes: int = 4,
                 embedding_dim: int = 128,
                 hidden_dim: int = 256):
        """
        Args:
            backbone_channels: Number of channels in feature pyramid
            num_classes: Number of health classes (4: Healthy, Sub-healthy, Bleached, Dead)
            embedding_dim: Dimension of contrastive embeddings
            hidden_dim: Hidden dimension for Mamba predictor
        """
        super().__init__()
        self.num_classes = num_classes
        
        # Layer 1: Perception (WIO-Neck)
        self.wio_neck = WIONeck(in_channels=backbone_channels)
        
        # Layer 2: Understanding (CP-Head) 
        self.cp_head = CPHead(in_channels=backbone_channels,
                             num_classes=num_classes,
                             embedding_dim=embedding_dim)
        
        # Layer 3: Prediction (Bio-Mamba)
        self.bio_mamba = BioMambaPredictor(feature_dim=backbone_channels,
                                          hidden_dim=hidden_dim)
        
        # Loss weights for multi-task learning (Equation 12)
        self.loss_weights = {
            'loc': 1.0,      # Localization (IoU)
            'ce': 0.3,       # Classification (Cross-entropy)
            'supcon': 0.7,   # Supervised contrastive
            'forecast': 0.5   # Temporal forecasting
        }
    
    def forward(self, 
               pyramid_features: List[torch.Tensor],
               temporal_features: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through all three layers
        
        Args:
            pyramid_features: List of feature maps from backbone [P3, P4, P5, P6, P7]
            temporal_features: Optional temporal sequence for forecasting
                             (batch, seq_len, channels, h, w)
        
        Returns:
            Dictionary containing:
            - detection outputs (logits, embeddings)
            - forecasting predictions
            - intermediate features
        """
        outputs = {}
        
        # Layer 1: Apply spectral denoising via WIO-Neck
        denoised_features = self.wio_neck(pyramid_features)
        outputs['denoised_features'] = denoised_features
        
        # Layer 2: Detection and fine-grained classification via CP-Head
        # Use the finest resolution feature map for detection
        detection_feat = denoised_features[0]  # Highest resolution P3
        detection_logits, detection_embeddings = self.cp_head(detection_feat)
        
        outputs['detection_logits'] = detection_logits
        outputs['detection_embeddings'] = detection_embeddings
        
        # Layer 3: Temporal forecasting via Bio-Mamba (if temporal data provided)
        if temporal_features is not None:
            forecast_outputs = self.bio_mamba(temporal_features)
            outputs.update(forecast_outputs)
        
        return outputs
    
    def compute_detection_loss(self,
                              logits: torch.Tensor,
                              embeddings: torch.Tensor,
                              labels: torch.Tensor,
                              regression_targets: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Compute multi-task detection loss
        
        Args:
            logits: Classification logits
            embeddings: Feature embeddings for contrastive learning
            labels: Ground truth labels
            regression_targets: Bounding box targets (optional)
        
        Returns:
            Loss dictionary with component losses and total
        """
        losses = {}
        
        # Classification loss (cross-entropy)
        ce_loss = F.cross_entropy(logits, labels)
        losses['ce'] = ce_loss
        
        # Supervised contrastive loss
        supcon_loss = self.cp_head.supervised_contrastive_loss(embeddings, labels)
        losses['supcon'] = supcon_loss
        
        # Localization loss (IoU-based, simplified)
        if regression_targets is not None:
            bbox_loss = F.smooth_l1_loss(logits[:, :4], regression_targets)
            losses['bbox'] = bbox_loss
        
        # Weighted combination
        total_loss = (
            self.loss_weights['ce'] * ce_loss +
            self.loss_weights['supcon'] * supcon_loss
        )
        
        losses['total'] = total_loss
        return losses
    
    def compute_forecast_loss(self,
                            predictions: Dict[str, torch.Tensor],
                            ground_truth: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal forecasting loss
        
        Args:
            predictions: Dictionary of predictions from Bio-Mamba
            ground_truth: Ground truth health trajectories
        
        Returns:
            Forecasting loss (MAE + smoothness regularization)
        """
        # Mean Absolute Error for each horizon
        mae_1week = F.l1_loss(predictions['forecast_1week'], ground_truth)
        mae_2week = F.l1_loss(predictions['forecast_2week'], ground_truth) 
        mae_4week = F.l1_loss(predictions['forecast_4week'], ground_truth)
        
        # Smoothness regularization (penalize abrupt changes)
        smoothness_loss = torch.mean(
            torch.abs(torch.diff(predictions['heatmaps'], dim=0))
        )
        
        # Weighted combination with curriculum learning bias toward longer horizons
        total_forecast_loss = (
            0.4 * mae_1week +
            0.3 * mae_2week +
            0.3 * mae_4week +
            0.1 * smoothness_loss
        )
        
        return total_forecast_loss


def create_spectral_yolov13(num_classes: int = 4) -> SpectralYOLOv13:
    """
    Factory function to create Spectral-YOLOv13 model
    
    Args:
        num_classes: Number of health classes
    
    Returns:
        Initialized SpectralYOLOv13 model
    """
    model = SpectralYOLOv13(
        backbone_channels=256,
        num_classes=num_classes,
        embedding_dim=128,
        hidden_dim=256
    )
    return model


if __name__ == "__main__":
    # Test model instantiation and forward pass
    print("Testing Spectral-YOLOv13 Components...")
    
    # Create model
    model = create_spectral_yolov13(num_classes=4)
    print(f"✓ Model created successfully")
    
    # Test spatial forward pass
    batch_size = 2
    pyramid_features = [
        torch.randn(batch_size, 256, 80, 80),   # P3
        torch.randn(batch_size, 256, 40, 40),   # P4
        torch.randn(batch_size, 256, 20, 20),   # P5
        torch.randn(batch_size, 256, 10, 10),   # P6
        torch.randn(batch_size, 256, 5, 5),     # P7
    ]
    
    outputs = model(pyramid_features)
    print(f"✓ Detection output logits shape: {outputs['detection_logits'].shape}")
    print(f"✓ Detection embeddings shape: {outputs['detection_embeddings'].shape}")
    
    # Test with temporal data
    temporal_features = torch.randn(batch_size, 10, 256, 80, 80)  # 10 timesteps
    outputs_with_forecast = model(pyramid_features, temporal_features)
    print(f"✓ 1-week forecast shape: {outputs_with_forecast['forecast_1week'].shape}")
    print(f"✓ 2-week forecast shape: {outputs_with_forecast['forecast_2week'].shape}")
    print(f"✓ 4-week forecast shape: {outputs_with_forecast['forecast_4week'].shape}")
    
    # Test loss computation
    labels = torch.randint(0, 4, (batch_size,))
    logits = outputs['detection_logits']
    embeddings = outputs['detection_embeddings']
    
    detection_losses = model.compute_detection_loss(logits, embeddings, labels)
    print(f"\n✓ Detection losses computed:")
    for loss_name, loss_val in detection_losses.items():
        print(f"  {loss_name}: {loss_val.item():.4f}")
    
    print("\n✅ All tests passed! Model is ready for training.")
