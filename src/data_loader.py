"""
Load and prepare IU X-Ray dataset for medical report generation
Uses MIMIC-CXR subset or simpler medical image dataset
"""

from datasets import load_dataset
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

class MedicalImageDataset(Dataset):
    def __init__(self, split='train', max_samples=None):
        """
        Load medical image captioning dataset
        Args:
            split: 'train' or 'test'
            max_samples: Limit number of samples (for quick testing)
        """
        print(f"Loading medical image {split} dataset...")
        
        try:
            # Try Indiana University Chest X-ray dataset
            self.dataset = load_dataset("alkzar90/CC-IU-chest-xray-collection", split=split)
        except:
            try:
                # Fallback: Use a general image captioning dataset for demo
                print("IU X-Ray not available, using COCO captioning as fallback...")
                self.dataset = load_dataset("HuggingFaceM4/COCO", split='train' if split == 'train' else 'test')
                self.is_coco = True
            except:
                raise ValueError("Could not load any suitable dataset")
        
        self.is_coco = hasattr(self, 'is_coco')
        
        if max_samples:
            self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))
        
        print(f"Loaded {len(self.dataset)} samples")
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        
        # Get image
        if self.is_coco:
            image = sample['image']
            report = sample['sentences']['raw'][0] if sample['sentences']['raw'] else "Normal chest x-ray."
        else:
            image = sample['image']
            # Try different field names for report
            report = sample.get('caption', sample.get('findings', sample.get('impression', 'Normal chest x-ray.')))
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image = self.transform(image)
        
        # Clean report
        if isinstance(report, list):
            report = report[0] if report else "Normal chest x-ray."
        report = ' '.join(str(report).split())  # Remove extra whitespace
        
        # Ensure report is not too long
        words = report.split()
        if len(words) > 100:
            report = ' '.join(words[:100])
        
        return {
            'image': image,
            'report': report
        }

# Create synthetic medical dataset for demo if real data fails
class SyntheticMedicalDataset(Dataset):
    def __init__(self, num_samples=1000):
        """Create synthetic medical image dataset"""
        print(f"Creating {num_samples} synthetic medical samples...")
        
        self.num_samples = num_samples
        
        # Predefined medical report templates
        self.templates = [
            "The lungs are clear. No acute cardiopulmonary abnormality. Heart size is normal.",
            "Cardiomegaly noted. Pulmonary vascular congestion present.",
            "Bilateral pleural effusions. No pneumothorax identified.",
            "Right lower lobe consolidation consistent with pneumonia. Left lung clear.",
            "No acute findings. Lungs are well expanded and clear.",
            "Mild pulmonary edema. Heart is enlarged. No pneumothorax.",
            "Left pleural effusion. Right lung clear. No consolidation.",
            "Normal chest radiograph. Heart and lungs are normal.",
            "Bilateral infiltrates. Cardiomegaly present. Recommend clinical correlation.",
            "Small right pneumothorax. Left lung clear. No effusion."
        ]
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Create synthetic grayscale "X-ray" image
        np.random.seed(idx)
        
        # Simulate chest X-ray appearance
        image_array = np.random.randint(50, 200, (224, 224), dtype=np.uint8)
        
        # Add some structure (ribs, heart)
        center_y, center_x = 112, 112
        for i in range(224):
            for j in range(224):
                dist = np.sqrt((i - center_y)**2 + (j - center_x)**2)
                if dist < 50:  # Heart region
                    image_array[i, j] = max(30, image_array[i, j] - 50)
        
        # Convert to PIL Image
        image = Image.fromarray(image_array, mode='L')
        image = image.convert('RGB')
        image = self.transform(image)
        
        # Get report
        report = self.templates[idx % len(self.templates)]
        
        return {
            'image': image,
            'report': report
        }

def get_dataloaders(batch_size=16, max_train=1000, max_val=200, use_synthetic=False):
    """Create train and validation dataloaders"""
    
    if use_synthetic:
        print("Using synthetic medical data for demo...")
        train_dataset = SyntheticMedicalDataset(num_samples=max_train)
        val_dataset = SyntheticMedicalDataset(num_samples=max_val)
    else:
        try:
            train_dataset = MedicalImageDataset('train', max_samples=max_train)
            val_dataset = MedicalImageDataset('test', max_samples=max_val)
        except Exception as e:
            print(f"Could not load real dataset: {e}")
            print("Falling back to synthetic data...")
            train_dataset = SyntheticMedicalDataset(num_samples=max_train)
            val_dataset = SyntheticMedicalDataset(num_samples=max_val)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, val_loader

if __name__ == "__main__":
    # Test data loading
    print("Testing data loader...")
    
    # Try real data first, fall back to synthetic
    train_loader, val_loader = get_dataloaders(batch_size=4, max_train=10, max_val=5)
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Get one batch
    batch = next(iter(train_loader))
    print(f"\nBatch image shape: {batch['image'].shape}")
    print(f"Sample reports:")
    for i, report in enumerate(batch['report'][:3]):
        print(f"  {i+1}. {report}")