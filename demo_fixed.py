# src/utils/clinicalbert_benchmark_runner.py
"""
Main benchmark runner for ClinicalBERT optimization assessment.
Coordinates profiling, optimization, and result collection for NLP models.
"""

import os
import csv
import time
import logging
from typing import Dict, List, Tuple, Any
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Dataset
import psutil
import GPUtil
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

import sys 
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.clinicalbert_base import ClinicalBERTBase
from src.models.optimized_clinicalbert import OptimizedClinicalBERT
from src.profiling.profiler import ModelProfiler
from src.profiling.metrics_collector import MetricsCollector


class ClinicalTextDataset(Dataset):
    """Simple dataset for clinical text classification."""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class ClinicalBERTBenchmarkRunner:
    """Orchestrates comprehensive benchmarking of ClinicalBERT optimizations."""
    
    def __init__(
        self,
        output_dir: str = "./results",
        device: str = "cpu",  # Fixed: use CPU by default
        batch_sizes: List[int] = [1, 4, 8],  # Reduced batch sizes for CPU
        sequence_lengths: List[int] = [128, 256]  # Reduced sequence lengths
    ):
        self.output_dir = Path(output_dir)
        self.device = torch.device(device)
        self.batch_sizes = batch_sizes
        self.sequence_lengths = sequence_lengths
        
        # Create output directories
        self.results_dir = self.output_dir / "results"
        self.profiles_dir = self.output_dir / "profiles"
        self.models_dir = self.output_dir / "models"
        self.logs_dir = self.output_dir / "logs" / "tensorboard"
        
        for dir_path in [self.results_dir, self.profiles_dir, self.models_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.profiler = ModelProfiler(device=self.device)
        self.metrics_collector = MetricsCollector()
        self.writer = SummaryWriter(log_dir=str(self.logs_dir))
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Generate synthetic clinical texts for benchmarking
        self.sample_texts = self._generate_sample_texts()
        
        # Initialize tokenizer for proper input generation
        self.tokenizer = None
        
    def _generate_sample_texts(self) -> List[str]:
        """Generate sample clinical texts for benchmarking."""
        return [
            "Patient presents with chest pain and shortness of breath. ECG shows ST elevation.",
            "The patient has a history of hypertension and diabetes mellitus type 2.",
            "Physical examination reveals bilateral lower extremity edema and jugular venous distention.",
            "Laboratory results indicate elevated troponin levels consistent with myocardial infarction.",
            "The patient responded well to treatment with beta-blockers and ACE inhibitors.",
            "Follow-up echocardiogram shows improved left ventricular function.",
            "Patient reports significant improvement in symptoms after medication adjustment.",
            "Discharge planning includes cardiac rehabilitation and lifestyle modifications.",
        ] * 20  # Repeat to get enough samples
    
    def run_comprehensive_benchmark(self) -> None:
        """Execute complete benchmarking suite for ClinicalBERT."""
        self.logger.info("Starting comprehensive ClinicalBERT benchmark...")
        
        results = []
        
        # 1. Baseline ClinicalBERT Benchmarking
        self.logger.info("Benchmarking baseline ClinicalBERT...")
        base_model = ClinicalBERTBase()
        
        # Set tokenizer for proper input generation
        self.tokenizer = base_model.tokenizer
        
        base_results = self._benchmark_model_variants(
            base_model, "baseline", "clinicalbert_base"
        )
        results.extend(base_results)
        
        # Save results
        self._save_results(results)
        self.logger.info("Benchmark complete! Results saved to benchmark_results.csv")
        
    def _benchmark_model_variants(
        self, 
        model: nn.Module, 
        optimization_technique: str,
        model_name: str
    ) -> List[Dict[str, Any]]:
        """Benchmark a model across all batch sizes and sequence lengths."""
        results = []
        model.to(self.device)
        model.eval()
        
        for batch_size in self.batch_sizes:
            for seq_length in self.sequence_lengths:
                self.logger.info(
                    f"Testing {model_name} with batch_size={batch_size}, seq_length={seq_length}"
                )
                
                # Create dummy input for the specific sequence length
                dummy_inputs = self._create_dummy_inputs(batch_size, seq_length)
                
                # Profile the model
                profile_data = self.profiler.profile_model(
                    model, dummy_inputs, f"{model_name}_batch_{batch_size}_seq_{seq_length}"
                )
                
                # Collect system metrics
                metrics = self._collect_system_metrics(model, dummy_inputs, batch_size, seq_length)
                
                # Combine results
                result = {
                    "model_variant": model_name,
                    "batch_size": batch_size,
                    "sequence_length": seq_length,
                    "device": str(self.device),
                    "optimization_technique": optimization_technique,
                    **profile_data,
                    **metrics
                }
                
                results.append(result)
                self.logger.info(f"Completed {model_name} - batch_size={batch_size}, seq_length={seq_length}")
        
        return results
    
    def _create_dummy_inputs(self, batch_size: int, seq_length: int) -> Dict[str, torch.Tensor]:
        """Create dummy inputs for benchmarking using proper tokenizer."""
        if self.tokenizer is None:
            raise ValueError("Tokenizer not initialized. Call run_comprehensive_benchmark() first.")
        
        # Get the actual vocabulary size from the tokenizer
        vocab_size = self.tokenizer.vocab_size
        
        # Create random token IDs within the valid vocabulary range
        # Use a smaller range to avoid special tokens
        input_ids = torch.randint(100, min(vocab_size - 100, 30000), (batch_size, seq_length), dtype=torch.long).to(self.device)
        
        # Create attention mask (all ones for simplicity)
        attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long).to(self.device)
        
        # Create token type IDs (all zeros for single sentence)
        token_type_ids = torch.zeros((batch_size, seq_length), dtype=torch.long).to(self.device)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids
        }
    
    def _collect_system_metrics(
        self, 
        model: nn.Module, 
        dummy_inputs: Dict[str, torch.Tensor],
        batch_size: int,
        seq_length: int
    ) -> Dict[str, Any]:
        """Collect system-level performance metrics."""
        metrics = {}
        
        # CPU and Memory metrics
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        
        metrics.update({
            "cpu_usage_percent": cpu_percent,
            "memory_usage_percent": memory.percent,
            "memory_available_gb": memory.available / (1024**3),
            "memory_used_gb": memory.used / (1024**3)
        })
        
        # GPU metrics (if available)
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]
                metrics.update({
                    "gpu_utilization": gpu.load * 100,
                    "gpu_memory_used": gpu.memoryUsed,
                    "gpu_memory_total": gpu.memoryTotal,
                    "gpu_temperature": gpu.temperature
                })
        except:
            metrics.update({
                "gpu_utilization": 0,
                "gpu_memory_used": 0,
                "gpu_memory_total": 0,
                "gpu_temperature": 0
            })
        
        return metrics
    
    def _save_results(self, results: List[Dict[str, Any]]) -> None:
        """Save benchmark results to CSV."""
        if not results:
            self.logger.warning("No results to save")
            return
        
        # Convert results to DataFrame
        df = pd.DataFrame(results)
        
        # Save to CSV
        csv_path = self.results_dir / "benchmark_results.csv"
        df.to_csv(csv_path, index=False)
        self.logger.info(f"Results saved to {csv_path}")
        
        # Save summary statistics
        summary_path = self.results_dir / "benchmark_summary.txt"
        with open(summary_path, 'w') as f:
            f.write("ClinicalBERT Benchmark Summary\n")
            f.write("=" * 50 + "\n\n")
            
            for _, row in df.iterrows():
                f.write(f"Model: {row['model_variant']}\n")
                f.write(f"Batch Size: {row['batch_size']}\n")
                f.write(f"Sequence Length: {row['sequence_length']}\n")
                f.write(f"Device: {row['device']}\n")
                f.write(f"CPU Usage: {row.get('cpu_usage_percent', 'N/A')}%\n")
                f.write(f"Memory Usage: {row.get('memory_usage_percent', 'N/A')}%\n")
                f.write("-" * 30 + "\n")


if __name__ == "__main__":
    # Initialize and run benchmark
    runner = ClinicalBERTBenchmarkRunner(
        output_dir="./results",
        device="cpu",  # Use CPU for compatibility
        batch_sizes=[1, 2],  # Small batch sizes for CPU
        sequence_lengths=[128]  # Single sequence length for testing
    )
    
    try:
        runner.run_comprehensive_benchmark()
        print("✅ Benchmark completed successfully!")
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
