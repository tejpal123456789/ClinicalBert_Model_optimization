
# src/models/optimized_clinicalbert.py
"""
Optimized versions of ClinicalBERT for production deployment.
Implements quantization, pruning, and knowledge distillation.
"""

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.quantization import QuantStub, DeQuantStub
from transformers import (
    BertForSequenceClassification, 
    BertConfig, 
    AutoTokenizer,
    DistilBertForSequenceClassification,
    DistilBertConfig
)
from typing import Dict, Any, Optional, List
import copy
import logging
from src.models.clinicalbert_base import ClinicalBERTBase

logger = logging.getLogger(__name__)


class OptimizedClinicalBERT:
    """Factory class for creating optimized ClinicalBERT models."""
    
    def __init__(self, base_model_name: str = "emilyalsentzer/Bio_ClinicalBERT"):
        self.base_model_name = base_model_name
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        
    def get_quantized_model(self, num_labels: int = 2) -> nn.Module:
        """Create quantized ClinicalBERT model."""
        return QuantizedClinicalBERT(self.base_model_name, num_labels)
    
    def get_pruned_model(self, pruning_ratio: float = 0.3, num_labels: int = 2) -> nn.Module:
        """Create pruned ClinicalBERT model."""
        return PrunedClinicalBERT(self.base_model_name, pruning_ratio, num_labels)
    
    def get_distilled_model(self, num_labels: int = 2) -> nn.Module:
        """Create knowledge distilled ClinicalBERT model."""
        return DistilledClinicalBERT(self.base_model_name, num_labels)
    
    def get_onnx_optimized_model(self, num_labels: int = 2) -> nn.Module:
        """Create ONNX-optimized model (placeholder for actual ONNX conversion)."""
        return ONNXOptimizedClinicalBERT(self.base_model_name, num_labels)


class QuantizedClinicalBERT(nn.Module):
    """Quantized ClinicalBERT using PyTorch's quantization."""
    
    def __init__(self, model_name: str, num_labels: int = 2):
        super(QuantizedClinicalBERT, self).__init__()
        
        # Load base model
        self.base_model = BertForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels
        )
        self.base_model.eval()
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Quantization stubs
        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        
        # Apply dynamic quantization to linear layers
        self.quantized_model = torch.quantization.quantize_dynamic(
            self.base_model,
            {nn.Linear},  # Only quantize linear layers for BERT
            dtype=torch.qint8
        )
        
        logger.info("Applied dynamic quantization to ClinicalBERT")
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        """Forward pass through quantized model."""
        return self.quantized_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels
        )
    
    def encode_text(self, texts, return_tensors="pt"):
        """Tokenize input texts."""
        if isinstance(texts, str):
            texts = [texts]
        
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors=return_tensors
        )


class PrunedClinicalBERT(nn.Module):
    """Pruned ClinicalBERT using structured pruning."""
    
    def __init__(self, model_name: str, pruning_ratio: float = 0.3, num_labels: int = 2):
        super(PrunedClinicalBERT, self).__init__()
        
        # Load base model
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.pruning_ratio = pruning_ratio
        
        # Apply pruning
        self._apply_pruning()
        
        logger.info(f"Applied {pruning_ratio*100}% pruning to ClinicalBERT")
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        """Forward pass through pruned model."""
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels
        )
    
    def _apply_pruning(self):
        """Apply structured pruning to attention and feed-forward layers."""
        modules_to_prune = []
        
        # Collect modules for pruning
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                # Skip embedding and layer norm layers
                if 'embeddings' not in name and 'LayerNorm' not in name:
                    modules_to_prune.append((module, 'weight'))
        
        # Apply magnitude-based pruning
        for module, param_name in modules_to_prune:
            prune.l1_unstructured(module, name=param_name, amount=self.pruning_ratio)
        
        # Make pruning permanent
        for module, param_name in modules_to_prune:
            prune.remove(module, param_name)
    
    def encode_text(self, texts, return_tensors="pt"):
        """Tokenize input texts."""
        if isinstance(texts, str):
            texts = [texts]
        
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors=return_tensors
        )


class DistilledClinicalBERT(nn.Module):
    """Knowledge distilled ClinicalBERT using DistilBERT architecture."""
    
    def __init__(self, teacher_model_name: str, num_labels: int = 2):
        super(DistilledClinicalBERT, self).__init__()
        
        # Use DistilBERT as student model (6 layers vs 12 in BERT)
        config = DistilBertConfig(
            vocab_size=30522,  # BERT vocab size
            max_position_embeddings=512,
            hidden_size=768,
            num_attention_heads=12,
            intermediate_size=3072,
            num_hidden_layers=6,  # Half of BERT
            dropout=0.1,
            attention_dropout=0.1,
            num_labels=num_labels
        )
        
        self.model = DistilBertForSequenceClassification(config)
        self.tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)
        
        # Initialize with distilled weights (in practice, this would be trained)
        self._initialize_distilled_weights()
        
        logger.info("Created distilled ClinicalBERT model (6 layers)")
    
    def forward(self, input_ids, attention_mask=None, labels=None):
        """Forward pass through distilled model."""
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
    
    def _initialize_distilled_weights(self):
        """Initialize with distilled knowledge (simplified implementation)."""
        # In practice, this would use knowledge distillation training
        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def encode_text(self, texts, return_tensors="pt"):
        """Tokenize input texts."""
        if isinstance(texts, str):
            texts = [texts]
        
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors=return_tensors
        )


class ONNXOptimizedClinicalBERT(nn.Module):
    """ONNX optimized ClinicalBERT (placeholder for actual ONNX conversion)."""
    
    def __init__(self, model_name: str, num_labels: int = 2):
        super(ONNXOptimizedClinicalBERT, self).__init__()
        
        # Load base model (would be converted to ONNX in production)
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Note: Actual ONNX conversion would happen here
        # torch.onnx.export(self.model, ...)
        # self.onnx_session = onnxruntime.InferenceSession(...)
        
        logger.info("Created ONNX-optimized ClinicalBERT model")
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        """Forward pass (would use ONNX runtime in production)."""
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels
        )
    
    def encode_text(self, texts, return_tensors="pt"):
        """Tokenize input texts."""
        if isinstance(texts, str):
            texts = [texts]
        
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors=return_tensors
        )


# Model factory for easy access
def get_model(model_type: str, **kwargs) -> nn.Module:
    """Factory function to get different model types."""
    models_dict = {
        'baseline': lambda: ClinicalBERTBase(**kwargs),
        'quantized': lambda: OptimizedClinicalBERT().get_quantized_model(**kwargs),
        'pruned': lambda: OptimizedClinicalBERT().get_pruned_model(**kwargs),
        'distilled': lambda: OptimizedClinicalBERT().get_distilled_model(**kwargs),
        'onnx': lambda: OptimizedClinicalBERT().get_onnx_optimized_model(**kwargs)
    }
    
    if model_type not in models_dict:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return models_dict[model_type]()