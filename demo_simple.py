"""
Simplified ClinicalBERT benchmark runner for testing.
"""

import os
import sys
import torch
import torch.nn as nn
import time
import logging
from typing import Dict, List, Any
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.clinicalbert_base import ClinicalBERTBase

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleBenchmarkRunner:
    """Simplified benchmark runner for ClinicalBERT."""
    
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.results = []
        
    def run_simple_benchmark(self):
        """Run a simple benchmark test."""
        logger.info("Starting simple ClinicalBERT benchmark...")
        
        # Load model
        logger.info("Loading ClinicalBERT model...")
        model = ClinicalBERTBase()
        model.to(self.device)
        model.eval()
        
        # Get tokenizer for proper input generation
        tokenizer = model.tokenizer
        vocab_size = tokenizer.vocab_size
        
        logger.info(f"Model loaded. Vocabulary size: {vocab_size}")
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Test different configurations
        test_configs = [
            {"batch_size": 1, "seq_length": 128},
            {"batch_size": 2, "seq_length": 128},
        ]
        
        for config in test_configs:
            batch_size = config["batch_size"]
            seq_length = config["seq_length"]
            
            logger.info(f"Testing batch_size={batch_size}, seq_length={seq_length}")
            
            # Create dummy inputs
            dummy_inputs = self._create_dummy_inputs(batch_size, seq_length, vocab_size)
            
            # Run inference
            start_time = time.time()
            
            with torch.no_grad():
                try:
                    outputs = model(**dummy_inputs)
                    inference_time = time.time() - start_time
                    
                    logger.info(f"✅ Success! Inference time: {inference_time:.3f}s")
                    
                    # Store results
                    result = {
                        "batch_size": batch_size,
                        "sequence_length": seq_length,
                        "inference_time": inference_time,
                        "device": str(self.device),
                        "vocab_size": vocab_size,
                        "model_parameters": sum(p.numel() for p in model.parameters())
                    }
                    self.results.append(result)
                    
                except Exception as e:
                    logger.error(f"❌ Failed: {e}")
        
        # Save results
        self._save_results()
        logger.info("Benchmark completed!")
        
    def _create_dummy_inputs(self, batch_size: int, seq_length: int, vocab_size: int) -> Dict[str, torch.Tensor]:
        """Create dummy inputs for benchmarking."""
        # Create random token IDs within valid vocabulary range
        input_ids = torch.randint(100, min(vocab_size - 100, 30000), (batch_size, seq_length), dtype=torch.long).to(self.device)
        
        # Create attention mask
        attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long).to(self.device)
        
        # Create token type IDs
        token_type_ids = torch.zeros((batch_size, seq_length), dtype=torch.long).to(self.device)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids
        }
    
    def _save_results(self):
        """Save benchmark results."""
        if not self.results:
            logger.warning("No results to save")
            return
        
        # Create results directory
        results_dir = Path("./results")
        results_dir.mkdir(exist_ok=True)
        
        # Save as text file
        results_file = results_dir / "simple_benchmark_results.txt"
        with open(results_file, 'w') as f:
            f.write("ClinicalBERT Simple Benchmark Results\n")
            f.write("=" * 50 + "\n\n")
            
            for i, result in enumerate(self.results, 1):
                f.write(f"Test {i}:\n")
                f.write(f"  Batch Size: {result['batch_size']}\n")
                f.write(f"  Sequence Length: {result['sequence_length']}\n")
                f.write(f"  Inference Time: {result['inference_time']:.3f}s\n")
                f.write(f"  Device: {result['device']}\n")
                f.write(f"  Vocabulary Size: {result['vocab_size']}\n")
                f.write(f"  Model Parameters: {result['model_parameters']:,}\n")
                f.write("-" * 30 + "\n")
        
        logger.info(f"Results saved to {results_file}")

if __name__ == "__main__":
    runner = SimpleBenchmarkRunner(device="cpu")
    
    try:
        runner.run_simple_benchmark()
        print("✅ Simple benchmark completed successfully!")
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
