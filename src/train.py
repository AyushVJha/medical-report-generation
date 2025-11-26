"""
Train medical report generation model
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import os
import json

from model import MedicalReportGenerator
from data_loader import get_dataloaders

class Trainer:
    def __init__(self, 
                 model,
                 train_loader,
                 val_loader,
                 device='cuda',
                 learning_rate=5e-5,
                 epochs=5,
                 save_dir='../models'):
        
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.save_dir = save_dir
        
        # Optimizer
        self.optimizer = AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=learning_rate,
            weight_decay=0.01
        )
        
        # Scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=len(train_loader) * epochs
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': []
        }
        
        os.makedirs(save_dir, exist_ok=True)
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            reports = batch['report']
            
            # Forward pass
            loss = self.model(images, reports)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self):
        """Validate model"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                images = batch['image'].to(self.device)
                reports = batch['report']
                
                loss = self.model(images, reports)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss
    
    def train(self):
        """Full training loop"""
        print("\n" + "="*60)
        print("TRAINING MEDICAL REPORT GENERATOR")
        print("="*60)
        
        best_val_loss = float('inf')
        
        for epoch in range(self.epochs):
            print(f"\nEpoch {epoch+1}/{self.epochs}")
            print("-" * 60)
            
            # Train
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            
            # Validate
            val_loss = self.validate()
            self.history['val_loss'].append(val_loss)
            
            print(f"\nEpoch {epoch+1} Summary:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint('best_model.pt')
                print(f"  Saved best model (val_loss: {val_loss:.4f})")
        
        # Save final model
        self.save_checkpoint('final_model.pt')
        
        # Save training history
        with open(f'{self.save_dir}/training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        print(f"Best validation loss: {best_val_loss:.4f}")
    
    def save_checkpoint(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }
        torch.save(checkpoint, f'{self.save_dir}/{filename}')

if __name__ == "__main__":
    # Configuration
    BATCH_SIZE = 8  # Adjust based on your GPU memory
    MAX_TRAIN_SAMPLES = 1000  # Use subset for faster training
    MAX_VAL_SAMPLES = 200
    EPOCHS = 3
    LEARNING_RATE = 5e-5
    
    # Check GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading data...")
    train_loader, val_loader = get_dataloaders(
        batch_size=BATCH_SIZE,
        max_train=MAX_TRAIN_SAMPLES,
        max_val=MAX_VAL_SAMPLES
    )
    
    # Initialize model
    print("\nInitializing model...")
    model = MedicalReportGenerator(freeze_encoder=True)  # Freeze ResNet for faster training
    
    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS
    )
    
    trainer.train()