# ===============================================================================
# PROFILER CODE - src/profiling/profiler.py
# ===============================================================================

"""
PyTorch Profiler integration for comprehensive model profiling.
This tells us EXACTLY what the AI is doing and how long each part takes.
"""

import torch
from torch.profiler import profile, record_function, ProfilerActivity
from pathlib import Path
from typing import Dict, Any, Optional
import time
import json
import logging

logger = logging.getLogger(__name__)

class ModelProfiler:
    """
    PyTorch Profiler wrapper for ClinicalBERT benchmarking.
    
    WHAT IT DOES:
    - Times every operation in your AI model (like a stopwatch for each step)
    - Tracks memory usage (how much RAM/GPU memory is used)
    - Saves detailed reports you can view in TensorBoard
    - Helps optimize your model for better performance
    
    REAL-WORLD ANALOGY:
    Like a fitness tracker for your AI - tells you which parts are "working hard"
    and which parts might be slowing things down.
    """
    
    def __init__(
        self, 
        device: str = "cuda", 
        output_dir: str = "./results/profiles"
    ):
        """
        Initialize the profiler.
        
        PARAMETERS:
        - device: "cuda" (GPU) or "cpu" - where to run profiling
        - output_dir: Where to save profiling results
        """
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories for different output formats
        (self.output_dir / "tensorboard").mkdir(exist_ok=True)
        (self.output_dir / "traces").mkdir(exist_ok=True)
        (self.output_dir / "summaries").mkdir(exist_ok=True)
        
        logger.info(f"ModelProfiler initialized on {self.device}")
        
    def profile_model(
        self, 
        model: torch.nn.Module, 
        input_data: Any, 
        run_name: str,
        num_warmup: int = 5,
        num_active: int = 10,
        export_chrome_trace: bool = False,
        export_tensorboard: bool = True
    ) -> Dict[str, Any]:
        """
        Profile a model's performance with detailed timing and memory analysis.
        
        PARAMETERS EXPLAINED:
        
        📊 model: The AI model to profile
        📝 input_data: Sample data to run through the model
        🏷️ run_name: Name for this profiling run (for saving files)
        🔥 num_warmup: How many "practice runs" before measuring
            - Why needed: First runs are slower (GPU needs to "warm up")
            - Like warming up before exercising
        ⏱️ num_active: How many measured runs to average
            - More runs = more accurate timing
            - Like timing yourself running 10 laps vs just 1
        📤 export_chrome_trace: Save trace file for Chrome browser viewing
        📊 export_tensorboard: Save data for TensorBoard visualization
        
        RETURNS:
        Dictionary with timing and memory statistics
        """
        
        print(f"\n🔬 Profiling model: {run_name}")
        print(f"   Device: {self.device}")
        print(f"   Warmup runs: {num_warmup}")
        print(f"   Measured runs: {num_active}")
        
        model.eval()  # Set model to evaluation mode (no training)
        
        # Configure what activities to profile
        activities = [ProfilerActivity.CPU]  # Always profile CPU
        if self.device.type == "cuda" and torch.cuda.is_available():
            activities.append(ProfilerActivity.CUDA)  # Also profile GPU if available
            print(f"   GPU profiling: Enabled")
        else:
            print(f"   GPU profiling: Disabled (using CPU)")
        
        profile_results = {}
        
        # THE MAIN PROFILING HAPPENS HERE
        with profile(
            activities=activities,              # What to monitor (CPU, GPU)
            record_shapes=True,                # Track tensor shapes
            profile_memory=True,               # Track memory usage
            with_stack=True,                   # Include Python call stack
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                str(self.output_dir / "tensorboard" / run_name)
            ) if export_tensorboard else None,
            schedule=torch.profiler.schedule(
                wait=1,                        # Skip 1 step at start
                warmup=num_warmup,            # Warmup steps
                active=num_active,            # Active profiling steps
                repeat=1                      # How many cycles
            )
        ) as prof:
            
            # Run the profiling loop
            total_steps = 1 + num_warmup + num_active
            for step in range(total_steps):
                # Mark this section for detailed profiling
                with record_function("model_inference"):
                    with torch.no_grad():  # Don't compute gradients (faster)
                        if isinstance(input_data, dict):
                            # For BERT-style models with multiple inputs
                            output = model(**input_data)
                        else:
                            # For simple models with single input
                            output = model(input_data)
                
                prof.step()  # Tell profiler this step is complete
                
                # Show progress
                if step % max(1, total_steps // 5) == 0:
                    print(f"   Progress: {step}/{total_steps} steps")
        
        print(f"   ✅ Profiling complete!")
        
        # EXTRACT TIMING INFORMATION
        events = prof.events()
        
        # Find our specific inference events
        inference_events = [e for e in events if e.name == "model_inference"]
        
        if inference_events:
            # Calculate timing statistics
            cpu_times = [e.cpu_time_total for e in inference_events]
            cuda_times = [getattr(e, 'cuda_time_total', 0) for e in inference_events]
            
            total_cpu_time = sum(cpu_times)
            total_cuda_time = sum(cuda_times)
            
            profile_results = {
                "total_cpu_time_us": total_cpu_time / 1000,  # Convert to microseconds
                "total_cuda_time_us": total_cuda_time / 1000,
                "avg_cpu_time_us": total_cpu_time / (1000 * len(cpu_times)),
                "avg_cuda_time_us": total_cuda_time / (1000 * len(cuda_times)) if cuda_times else 0,
                "num_iterations": len(inference_events)
            }
        else:
            print("   ⚠️ Warning: No inference events found")
            profile_results = {"error": "No profiling events captured"}
        
        # MEMORY PROFILING
        memory_usage = 0
        if self.device.type == "cuda" and torch.cuda.is_available():
            memory_usage = torch.cuda.max_memory_allocated(self.device) / (1024**2)  # MB
            torch.cuda.reset_peak_memory_stats(self.device)
            profile_results["peak_gpu_memory_mb"] = memory_usage
        
        # SAVE DETAILED PROFILES
        self._save_profile_details(prof, run_name, export_chrome_trace)
        
        print(f"   📊 Results: {profile_results}")
        return profile_results
    
    def _save_profile_details(
        self, 
        prof: profile, 
        run_name: str, 
        export_chrome_trace: bool = False
    ) -> None:
        """Save detailed profiling information in multiple formats."""
        
        if export_chrome_trace:
            # Chrome trace format (view in chrome://tracing)
            trace_file = self.output_dir / "traces" / f"{run_name}_trace.json"
            prof.export_chrome_trace(str(trace_file))
            print(f"   📁 Chrome trace saved: {trace_file}")
        
        # Text summary
        summary_file = self.output_dir / "summaries" / f"{run_name}_summary.txt"
        with open(summary_file, 'w') as f:
            # CPU operations summary
            f.write("=== CPU Operations Summary ===\n")
            f.write(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))
            
            # GPU operations summary (if available)
            if any(event.cuda_time_total > 0 for event in prof.events()):
                f.write("\n\n=== GPU Operations Summary ===\n")
                f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
            
            # Memory summary
            f.write(f"\n\n=== Memory Usage ===\n")
            if hasattr(prof, 'key_averages'):
                memory_events = [e for e in prof.events() if hasattr(e, 'cpu_memory_usage')]
                if memory_events:
                    f.write("Memory events found and analyzed.\n")
                else:
                    f.write("No detailed memory events captured.\n")
        
        print(f"   📁 Summary saved: {summary_file}")
