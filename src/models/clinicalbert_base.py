# src/models/clinicalbert_base.py
"""
Base ClinicalBERT implementation for benchmarking.
"""

import torch
import torch.nn as nn
from transformers import (
    AutoModel, 
    AutoTokenizer, 
    AutoConfig,
    BertForSequenceClassification,
    BertTokenizer
)
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class ClinicalBERTBase(nn.Module):
    """Base ClinicalBERT model for benchmarking."""
    
    def __init__(
        self, 
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        num_labels: int = 2,  # Binary classification by default
        max_length: int = 512
    ):
        super(ClinicalBERTBase, self).__init__()
        
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(
            model_name, 
            num_labels=num_labels
        )
        
        # Load the model for sequence classification
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            config=self.config
        )
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        logger.info(f"Loaded ClinicalBERT model: {model_name}")
        logger.info(f"Model parameters: {self.count_parameters():,}")
    
    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through the model."""
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels
        )
        
        return {
            'logits': outputs.logits,
            'loss': outputs.loss if labels is not None else None,
            'hidden_states': outputs.hidden_states if self.config.output_hidden_states else None,
            'attentions': outputs.attentions if self.config.output_attentions else None
        }
    
    def encode_text(self, texts, return_tensors: str = "pt"):
        """Tokenize input texts."""
        if isinstance(texts, str):
            texts = [texts]
        
        encoding = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors=return_tensors
        )
        
        return encoding
    
    def predict(self, texts, device: str = "cuda"):
        """Make predictions on input texts."""
        self.eval()
        
        # Encode texts
        encoding = self.encode_text(texts)
        
        # Move to device
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        # Apply softmax for probabilities
        probabilities = torch.softmax(outputs['logits'], dim=-1)
        predictions = torch.argmax(probabilities, dim=-1)
        
        return {
            'predictions': predictions.cpu().numpy(),
            'probabilities': probabilities.cpu().numpy(),
            'logits': outputs['logits'].cpu().numpy()
        }
    
    def count_parameters(self) -> int:
        """Count total parameters in the model."""
        return sum(p.numel() for p in self.parameters())
    
    def count_trainable_parameters(self) -> int:
        """Count trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Return model information."""
        total_params = self.count_parameters()
        trainable_params = self.count_trainable_parameters()
        
        return {
            "architecture": "ClinicalBERT",
            "model_name": self.model_name,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "model_size_mb": sum(p.numel() * p.element_size() for p in self.parameters()) / (1024**2),
            "max_length": self.max_length,
            "num_labels": self.num_labels,
            "vocab_size": len(self.tokenizer)
        }
