"""
Medical Report Generation Model
ResNet-50 (visual encoder) + GPT-2 (text decoder)
"""

import torch
import torch.nn as nn
from torchvision import models
from transformers import GPT2LMHeadModel, GPT2Tokenizer

class MedicalReportGenerator(nn.Module):
    def __init__(self, 
                 visual_encoder='resnet50',
                 text_decoder='gpt2',
                 freeze_encoder=False):
        super().__init__()
        
        print("Initializing Medical Report Generator...")
        
        # Visual Encoder (ResNet-50)
        if visual_encoder == 'resnet50':
            resnet = models.resnet50(weights='DEFAULT')
            # Remove final classification layer
            self.visual_encoder = nn.Sequential(*list(resnet.children())[:-1])
            self.visual_feature_dim = 2048
        
        if freeze_encoder:
            for param in self.visual_encoder.parameters():
                param.requires_grad = False
        
        # Text Decoder (GPT-2)
        self.tokenizer = GPT2Tokenizer.from_pretrained(text_decoder)
        self.text_decoder = GPT2LMHeadModel.from_pretrained(text_decoder)
        
        # Add padding token
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.text_decoder.config.pad_token_id = self.tokenizer.eos_token_id
        
        # Projection layer: visual features -> text embedding space
        text_embed_dim = self.text_decoder.config.n_embd
        self.visual_projection = nn.Linear(self.visual_feature_dim, text_embed_dim)
        
        print(f"Visual encoder: {visual_encoder} (output dim: {self.visual_feature_dim})")
        print(f"Text decoder: {text_decoder} (embed dim: {text_embed_dim})")
        print(f"Vocab size: {len(self.tokenizer)}")
    
    def forward(self, images, reports=None, max_length=128):
        """
        Args:
            images: (batch_size, 3, 224, 224)
            reports: (batch_size,) list of strings (for training)
            max_length: maximum report length
        
        Returns:
            If training (reports provided): loss
            If inference: generated report tokens
        """
        batch_size = images.size(0)
        
        # Extract visual features
        visual_features = self.visual_encoder(images)  # (batch, 2048, 1, 1)
        visual_features = visual_features.squeeze(-1).squeeze(-1)  # (batch, 2048)
        
        # Project to text embedding space
        visual_embeds = self.visual_projection(visual_features)  # (batch, embed_dim)
        visual_embeds = visual_embeds.unsqueeze(1)  # (batch, 1, embed_dim)
        
        if reports is not None:
            # Training mode
            # Tokenize reports
            tokenized = self.tokenizer(
                reports,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            )
            input_ids = tokenized['input_ids'].to(images.device)
            attention_mask = tokenized['attention_mask'].to(images.device)
            
            # Get text embeddings
            text_embeds = self.text_decoder.transformer.wte(input_ids)  # (batch, seq_len, embed_dim)
            
            # Concatenate visual and text embeddings
            combined_embeds = torch.cat([visual_embeds, text_embeds], dim=1)  # (batch, 1+seq_len, embed_dim)
            
            # Create attention mask for combined input
            visual_attention = torch.ones(batch_size, 1, device=images.device, dtype=attention_mask.dtype)
            combined_attention = torch.cat([visual_attention, attention_mask], dim=1)
            
            # Create labels with -100 for visual token (ignored in loss)
            visual_labels = torch.full((batch_size, 1), -100, device=images.device, dtype=input_ids.dtype)
            combined_labels = torch.cat([visual_labels, input_ids], dim=1)
            
            # Forward through GPT-2
            outputs = self.text_decoder(
                inputs_embeds=combined_embeds,
                attention_mask=combined_attention,
                labels=combined_labels
            )
            
            return outputs.loss
        
        else:
            # Inference mode - generate report
            generated = self.text_decoder.generate(
                inputs_embeds=visual_embeds,
                max_length=max_length,
                num_beams=5,
                early_stopping=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            
            return generated
    
    def generate_report(self, image, max_length=128):
        """Generate report from single image"""
        self.eval()
        with torch.no_grad():
            if len(image.shape) == 3:
                image = image.unsqueeze(0)  # Add batch dimension
            
            generated_ids = self.forward(image, reports=None, max_length=max_length)
            report = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            
        return report

if __name__ == "__main__":
    # Test model
    print("Testing model...")
    
    model = MedicalReportGenerator()
    
    # Test forward pass
    dummy_images = torch.randn(2, 3, 224, 224)
    dummy_reports = [
        "The lungs are clear. No acute findings.",
        "Cardiomegaly noted. Pulmonary edema present."
    ]
    
    # Training mode
    model.train()
    loss = model(dummy_images, dummy_reports)
    print(f"\nTraining loss: {loss.item():.4f}")
    
    # Inference mode
    model.eval()
    report = model.generate_report(dummy_images[0])
    print(f"\nGenerated report: {report}")
    
    print("\nModel test successful!")