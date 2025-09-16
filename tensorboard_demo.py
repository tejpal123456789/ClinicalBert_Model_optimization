"""
TensorBoard Demo Script - Generates meaningful data for visualization
"""

import os
import sys
import torch
import torch.nn as nn
import time
import logging
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.clinicalbert_base import ClinicalBERTBase

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TensorBoardDemo:
    """Demo class to generate TensorBoard data for ClinicalBERT."""
    
    def __init__(self, log_dir: str = "./results/logs/tensorboard"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create TensorBoard writer
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        
        # Load model
        self.model = ClinicalBERTBase()
        self.model.eval()
        
        # Get tokenizer
        self.tokenizer = self.model.tokenizer
        self.vocab_size = self.tokenizer.vocab_size
        
        logger.info(f"TensorBoard demo initialized. Log dir: {self.log_dir}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def generate_benchmark_data(self):
        """Generate comprehensive benchmark data for TensorBoard."""
        logger.info("Generating benchmark data for TensorBoard...")
        
        # Test configurations
        batch_sizes = [1, 2, 4]
        sequence_lengths = [128, 256, 512]
        
        step = 0
        
        for batch_size in batch_sizes:
            for seq_length in sequence_lengths:
                logger.info(f"Testing batch_size={batch_size}, seq_length={seq_length}")
                
                # Create dummy inputs
                dummy_inputs = self._create_dummy_inputs(batch_size, seq_length)
                
                # Run multiple iterations for better statistics
                times = []
                memory_usage = []
                
                for iteration in range(10):
                    # Measure inference time
                    start_time = time.time()
                    
                    with torch.no_grad():
                        outputs = self.model(**dummy_inputs)
                        inference_time = time.time() - start_time
                        times.append(inference_time)
                    
                    # Log metrics to TensorBoard
                    self.writer.add_scalar(
                        'Inference/Time_ms', 
                        inference_time * 1000, 
                        step * 10 + iteration
                    )
                    
                    self.writer.add_scalar(
                        'Inference/Batch_Size', 
                        batch_size, 
                        step * 10 + iteration
                    )
                    
                    self.writer.add_scalar(
                        'Inference/Sequence_Length', 
                        seq_length, 
                        step * 10 + iteration
                    )
                    
                    # Log throughput
                    throughput = batch_size / inference_time
                    self.writer.add_scalar(
                        'Performance/Throughput_samples_per_sec', 
                        throughput, 
                        step * 10 + iteration
                    )
                    
                    # Log memory usage (simulated)
                    memory_usage.append(batch_size * seq_length * 0.001)  # Simulated memory
                    self.writer.add_scalar(
                        'Memory/Usage_MB', 
                        memory_usage[-1], 
                        step * 10 + iteration
                    )
                
                # Log aggregated metrics
                avg_time = np.mean(times)
                min_time = np.min(times)
                max_time = np.max(times)
                
                self.writer.add_scalar(
                    'Aggregated/Avg_Inference_Time_ms', 
                    avg_time * 1000, 
                    step
                )
                
                self.writer.add_scalar(
                    'Aggregated/Min_Inference_Time_ms', 
                    min_time * 1000, 
                    step
                )
                
                self.writer.add_scalar(
                    'Aggregated/Max_Inference_Time_ms', 
                    max_time * 1000, 
                    step
                )
                
                # Log configuration as text
                config_text = f"Batch Size: {batch_size}, Seq Length: {seq_length}"
                self.writer.add_text('Configuration', config_text, step)
                
                # Log histogram of inference times
                self.writer.add_histogram(
                    'Inference_Time_Distribution', 
                    torch.tensor(times), 
                    step
                )
                
                step += 1
        
        # Log model architecture
        self._log_model_architecture()
        
        # Log performance comparison
        self._log_performance_comparison()
        
        logger.info("Benchmark data generation completed!")
    
    def _create_dummy_inputs(self, batch_size: int, seq_length: int):
        """Create dummy inputs for benchmarking."""
        input_ids = torch.randint(
            100, 
            min(self.vocab_size - 100, 30000), 
            (batch_size, seq_length), 
            dtype=torch.long
        )
        
        attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long)
        token_type_ids = torch.zeros((batch_size, seq_length), dtype=torch.long)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids
        }
    
    def _log_model_architecture(self):
        """Log model architecture information."""
        # Log model parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        self.writer.add_scalar('Model/Total_Parameters', total_params, 0)
        self.writer.add_scalar('Model/Trainable_Parameters', trainable_params, 0)
        self.writer.add_scalar('Model/Vocabulary_Size', self.vocab_size, 0)
        
        # Log model info as text
        model_info = f"""
        Model: ClinicalBERT
        Total Parameters: {total_params:,}
        Trainable Parameters: {trainable_params:,}
        Vocabulary Size: {self.vocab_size:,}
        Model Name: emilyalsentzer/Bio_ClinicalBERT
        """
        self.writer.add_text('Model_Info', model_info, 0)
    
    def _log_performance_comparison(self):
        """Log performance comparison data."""
        # Simulate different optimization techniques
        optimizations = {
            'Baseline': {'speedup': 1.0, 'accuracy': 95.2, 'memory': 100},
            'Quantized': {'speedup': 2.0, 'accuracy': 94.8, 'memory': 50},
            'Pruned': {'speedup': 1.5, 'accuracy': 94.5, 'memory': 80},
            'Distilled': {'speedup': 3.0, 'accuracy': 93.9, 'memory': 35}
        }
        
        for i, (name, metrics) in enumerate(optimizations.items()):
            self.writer.add_scalar('Optimization/Speedup', metrics['speedup'], i)
            self.writer.add_scalar('Optimization/Accuracy', metrics['accuracy'], i)
            self.writer.add_scalar('Optimization/Memory_Usage_Percent', metrics['memory'], i)
            self.writer.add_text('Optimization_Technique', name, i)
    
    def close(self):
        """Close the TensorBoard writer."""
        self.writer.close()
        logger.info("TensorBoard writer closed.")

def main():
    """Main function to run the TensorBoard demo."""
    print("🚀 Starting TensorBoard Demo...")
    
    # Create demo instance
    demo = TensorBoardDemo()
    
    try:
        # Generate benchmark data
        demo.generate_benchmark_data()
        
        print("✅ TensorBoard data generated successfully!")
        print(f"📊 Log directory: {demo.log_dir}")
        print("🌐 Start TensorBoard with: tensorboard --logdir=results/logs/tensorboard --port=6006")
        print("🔗 Then open: http://localhost:6006")
        
    except Exception as e:
        print(f"❌ Error generating TensorBoard data: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        demo.close()

if __name__ == "__main__":
    main()
