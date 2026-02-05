"""
Training Script for Spectral-YOLOv13
Complete end-to-end training pipeline with multi-task learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from spectral_yolov13 import create_spectral_yolov13


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training hyperparameters (Table 1 from paper)"""
    optimizer: str = 'AdamW'
    base_lr: float = 0.001
    batch_size: int = 16
    warmup_epochs: int = 5
    total_epochs: int = 100
    lr_schedule: str = 'cosine'  # cosine annealing
    weight_decay: float = 0.0005
    dwtavelet: str = 'db4'
    supcon_temperature: float = 0.1
    forecast_loss_weight: float = 0.5
    mamba_hidden_dim: int = 256
    
    # Detection loss weights
    loc_weight: float = 1.0
    ce_weight: float = 0.3
    supcon_weight: float = 0.7
    forecast_weight: float = 0.5
    
    num_classes: int = 4
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


class CoralHealthDataset(Dataset):
    """
    Simulated Coral Health Dataset (CR-Mix++)
    In practice, load actual images and annotations from disk
    """
    
    def __init__(self,
                 num_samples: int = 1000,
                 sequence_length: int = 672,  # 4 weeks at 2 frames/day
                 include_temporal: bool = False,
                 split: str = 'train'):
        """
        Args:
            num_samples: Number of training samples
            sequence_length: Temporal sequence length
            include_temporal: Whether to return temporal sequences
            split: 'train', 'val', or 'test'
        """
        self.num_samples = num_samples
        self.sequence_length = sequence_length
        self.include_temporal = include_temporal
        self.split = split
        
        # Health class distribution (from Table 3)
        self.class_distribution = {
            0: 0.352,  # Healthy
            1: 0.284,  # Sub-healthy
            2: 0.221,  # Bleached
            3: 0.143   # Dead
        }
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            Dictionary with:
            - spatial features (temporal sequence if include_temporal=True)
            - labels
            - bounding boxes (optional)
            - temporal trajectories (optional)
        """
        # Simulate feature pyramid
        pyramid_features = {
            'P3': torch.randn(256, 80, 80),  # Highest resolution
            'P4': torch.randn(256, 40, 40),
            'P5': torch.randn(256, 20, 20),
            'P6': torch.randn(256, 10, 10),
            'P7': torch.randn(256, 5, 5),    # Lowest resolution
        }
        
        # Health label (random from class distribution)
        class_probs = list(self.class_distribution.values())
        label = np.random.choice(4, p=class_probs)
        
        # Detection targets (bounding boxes)
        num_detections = np.random.randint(1, 10)
        bboxes = torch.rand(num_detections, 4)  # x1, y1, x2, y2 normalized
        bbox_labels = torch.randint(0, 4, (num_detections,))
        
        sample = {
            'pyramid_features': [
                pyramid_features['P3'],
                pyramid_features['P4'],
                pyramid_features['P5'],
                pyramid_features['P6'],
                pyramid_features['P7'],
            ],
            'label': torch.tensor(label, dtype=torch.long),
            'bboxes': bboxes,
            'bbox_labels': bbox_labels,
        }
        
        # Add temporal data if requested
        if self.include_temporal:
            # Temporal sequence of features
            temporal_sequence = torch.randn(self.sequence_length, 256, 80, 80)
            
            # Health trajectory (continuous degradation or recovery)
            health_trajectory = self._generate_health_trajectory(label)
            
            sample['temporal_sequence'] = temporal_sequence
            sample['health_trajectory'] = health_trajectory
        
        return sample
    
    def _generate_health_trajectory(self, initial_label: int) -> torch.Tensor:
        """
        Generate realistic health trajectory based on initial state
        
        Models continuous degradation (low frequency) rather than discrete jumps
        """
        seq_len = self.sequence_length
        
        # Health score: 1.0 = Healthy, 0.0 = Dead
        health_scores = np.ones(seq_len)
        
        # Degradation patterns based on initial state
        if initial_label == 0:  # Healthy
            # Stable or slow degradation
            trend = np.linspace(1.0, 0.8, seq_len)
            noise = np.random.normal(0, 0.02, seq_len)
        elif initial_label == 1:  # Sub-healthy
            # Moderate degradation
            trend = np.linspace(0.8, 0.4, seq_len)
            noise = np.random.normal(0, 0.03, seq_len)
        elif initial_label == 2:  # Bleached
            # Rapid degradation
            trend = np.linspace(0.4, 0.1, seq_len)
            noise = np.random.normal(0, 0.04, seq_len)
        else:  # Dead
            # Already dead, stable at zero
            trend = np.zeros(seq_len)
            noise = np.random.normal(0, 0.01, seq_len)
        
        # Combine trend and noise, clip to valid range
        health_trajectory = np.clip(trend + noise, 0, 1)
        
        return torch.tensor(health_trajectory, dtype=torch.float32)


class CoralHealthMonitor:
    """Training monitor for logging metrics"""
    
    def __init__(self):
        self.metrics = {
            'train_loss': [],
            'val_loss': [],
            'detection_mAP': [],
            'subhealthy_ap': [],
            'forecast_mae': [],
        }
    
    def update(self, metric_name: str, value: float):
        if metric_name in self.metrics:
            self.metrics[metric_name].append(value)
    
    def log_epoch(self, epoch: int, phase: str):
        logger.info(f"Epoch {epoch} ({phase}): " +
                   " | ".join([f"{k}={v[-1]:.4f}" 
                             for k, v in self.metrics.items() 
                             if v and phase in k]))


class Trainer:
    """Main training class for Spectral-YOLOv13"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)
        
        # Initialize model
        self.model = create_spectral_yolov13(num_classes=config.num_classes)
        self.model = self.model.to(self.device)
        
        # Set loss weights on model
        self.model.loss_weights = {
            'loc': config.loc_weight,
            'ce': config.ce_weight,
            'supcon': config.supcon_weight,
            'forecast': config.forecast_weight,
        }
        
        # Optimizer (AdamW with weight decay)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.base_lr,
            weight_decay=config.weight_decay
        )
        
        # Learning rate scheduler (cosine annealing)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.total_epochs,
            eta_min=1e-6
        )
        
        # Monitoring
        self.monitor = CoralHealthMonitor()
        self.best_val_loss = float('inf')
    
    def train_epoch(self, 
                   train_loader: DataLoader,
                   epoch: int) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch} (Train)")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            pyramid_features = [f.to(self.device) for f in batch['pyramid_features']]
            labels = batch['label'].to(self.device)
            
            # Forward pass (detection)
            outputs = self.model(pyramid_features)
            detection_logits = outputs['detection_logits']
            detection_embeddings = outputs['detection_embeddings']
            
            # Detection loss
            detection_losses = self.model.compute_detection_loss(
                detection_logits,
                detection_embeddings,
                labels
            )
            loss = detection_losses['total']
            
            # Add forecasting loss if temporal data available
            if 'temporal_sequence' in batch:
                temporal_sequence = batch['temporal_sequence'].to(self.device)
                health_trajectory = batch['health_trajectory'].to(self.device)
                
                # Reshape temporal sequence for Bio-Mamba
                batch_size = temporal_sequence.shape[0]
                temporal_reshaped = temporal_sequence.view(
                    batch_size, self.config.mamba_hidden_dim, -1, 1, 1
                )
                
                # Get temporal predictions
                forecast_outputs = self.model.bio_mamba(temporal_sequence)
                
                # Compute forecast loss
                forecast_loss = self.model.compute_forecast_loss(
                    forecast_outputs,
                    health_trajectory.unsqueeze(1)
                )
                
                # Weighted combination
                loss = loss + self.config.forecast_weight * forecast_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Update prototype bank for CP-Head
            self.model.cp_head.update_prototypes(
                detection_embeddings.detach(),
                labels
            )
            
            total_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item():.4f})
        
        avg_loss = total_loss / len(train_loader)
        self.monitor.update('train_loss', avg_loss)
        
        return avg_loss
    
    def validate(self, val_loader: DataLoader, epoch: int) -> float:
        """Validation pass"""
        self.model.eval()
        total_loss = 0.0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc=f"Epoch {epoch} (Val)")
            
            for batch in progress_bar:
                pyramid_features = [f.to(self.device) for f in batch['pyramid_features']]
                labels = batch['label'].to(self.device)
                
                # Forward pass
                outputs = self.model(pyramid_features)
                detection_logits = outputs['detection_logits']
                detection_embeddings = outputs['detection_embeddings']
                
                # Compute loss
                detection_losses = self.model.compute_detection_loss(
                    detection_logits,
                    detection_embeddings,
                    labels
                )
                loss = detection_losses['total']
                
                total_loss += loss.item()
                
                # Store predictions for metrics
                preds = detection_logits.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                progress_bar.set_postfix({'loss': loss.item():.4f})
        
        avg_loss = total_loss / len(val_loader)
        self.monitor.update('val_loss', avg_loss)
        
        # Compute accuracy metrics
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        accuracy = (all_preds == all_labels).mean()
        
        logger.info(f"Validation Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        return avg_loss
    
    def train(self,
             train_loader: DataLoader,
             val_loader: DataLoader,
             save_path: str = '/home/claude/best_model.pt'):
        """Complete training loop"""
        logger.info("Starting training...")
        logger.info(f"Config: {self.config}")
        
        for epoch in range(1, self.config.total_epochs + 1):
            # Warmup phase
            if epoch <= self.config.warmup_epochs:
                warmup_factor = epoch / self.config.warmup_epochs
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.config.base_lr * warmup_factor
            
            # Train epoch
            train_loss = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_loss = self.validate(val_loader, epoch)
            
            # Update learning rate
            self.scheduler.step()
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                torch.save(self.model.state_dict(), save_path)
                logger.info(f"✓ Best model saved (loss: {val_loss:.4f})")
            
            logger.info(f"Epoch {epoch}/{self.config.total_epochs} - "
                       f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        logger.info("Training completed!")
        return self.monitor


def main():
    """Main training script"""
    # Configuration
    config = TrainingConfig(
        batch_size=16,
        total_epochs=100,
        base_lr=0.001,
    )
    
    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = CoralHealthDataset(
        num_samples=800,
        include_temporal=True,
        split='train'
    )
    val_dataset = CoralHealthDataset(
        num_samples=200,
        include_temporal=True,
        split='val'
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Initialize trainer
    trainer = Trainer(config)
    
    # Train model
    monitor = trainer.train(
        train_loader,
        val_loader,
        save_path='/home/claude/spectral_yolov13_best.pt'
    )
    
    # Save training metrics
    import json
    metrics_path = '/home/claude/training_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(monitor.metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
