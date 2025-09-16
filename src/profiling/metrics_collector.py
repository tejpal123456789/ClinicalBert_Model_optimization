# ===============================================================================
# METRICS COLLECTOR CODE - src/profiling/metrics_collector.py  
# ===============================================================================

"""
System-level metrics collection for comprehensive benchmarking.
This monitors your computer's performance while AI is running.
"""

import psutil
import time
import threading
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from contextlib import contextmanager
import numpy as np
import logging
import json

logger = logging.getLogger(__name__)

# Try to import GPU monitoring libraries
try:
    import GPUtil
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    print("⚠️ GPUtil not available - GPU monitoring disabled")

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False
    print("⚠️ pynvml not available - advanced GPU monitoring disabled")

@dataclass
class SystemMetrics:
    """
    Container for system-level metrics at a single point in time.
    
    WHAT EACH METRIC MEANS:
    
    🕒 timestamp: When this measurement was taken
    🖥️ cpu_percent: How busy the CPU is (0-100%)
    💾 memory_used_mb: How much RAM is being used (megabytes)
    📊 memory_percent: Percentage of total RAM being used
    🎮 gpu_utilization: How busy the GPU is (0-100%)
    💿 gpu_memory_used_mb: How much GPU memory is used
    💿 gpu_memory_total_mb: Total available GPU memory
    🌡️ gpu_temperature: GPU temperature in Celsius
    """
    timestamp: float
    cpu_percent: float
    memory_used_mb: float
    memory_percent: float
    gpu_utilization: float = 0.0
    gpu_memory_used_mb: float = 0.0
    gpu_memory_total_mb: float = 0.0
    gpu_temperature: float = 0.0

@dataclass  
class PerformanceMetrics:
    """
    Container for AI model performance metrics.
    
    WHAT EACH METRIC MEANS:
    
    ⏱️ latency_ms: How long one prediction takes (milliseconds)
    🚀 throughput_samples_sec: How many predictions per second
    🔄 model_loading_time_ms: How long to load the model
    🥇 first_inference_ms: First prediction (usually slower)
    📊 avg_inference_ms: Average prediction time
    📈 std_inference_ms: How consistent the timing is
    🎯 p50_inference_ms: Median prediction time
    📊 p95_inference_ms: 95th percentile (worst 5% of times)
    ⚠️ p99_inference_ms: 99th percentile (worst 1% of times)
    """
    latency_ms: float
    throughput_samples_sec: float
    model_loading_time_ms: float
    first_inference_ms: float
    avg_inference_ms: float
    std_inference_ms: float
    p50_inference_ms: float
    p95_inference_ms: float
    p99_inference_ms: float

class MetricsCollector:
    """
    Comprehensive metrics collector for ML model benchmarking.
    
    WHAT IT DOES:
    - Runs in background while your AI is working
    - Monitors CPU, RAM, GPU usage every 0.1 seconds
    - Calculates statistics (average, max, percentiles)
    - Helps identify performance bottlenecks
    
    REAL-WORLD ANALOGY:
    Like a dashcam for your computer - constantly recording what's happening
    so you can analyze performance later.
    """
    
    def __init__(self, collection_interval: float = 0.1):
        """
        Initialize the metrics collector.
        
        PARAMETERS:
        collection_interval: How often to take measurements (seconds)
        - 0.1 = 10 times per second (good balance of detail vs overhead)
        - 0.01 = 100 times per second (very detailed, but uses more CPU)
        - 1.0 = once per second (less detailed, but minimal overhead)
        """
        self.collection_interval = collection_interval
        self.is_collecting = False
        self.metrics_history: List[SystemMetrics] = []
        self.collection_thread: Optional[threading.Thread] = None
        
        logger.info(f"MetricsCollector initialized (interval: {collection_interval}s)")
        
    @contextmanager
    def collect_system_metrics(self):
        """
        Context manager for collecting system metrics during execution.
        
        USAGE:
        with metrics_collector.collect_system_metrics():
            # Your AI code runs here
            result = model.predict(data)
        # Metrics automatically collected and stopped
        """
        self.start_collection()
        try:
            yield self
        finally:
            self.stop_collection()
    
    def start_collection(self):
        """Start collecting system metrics in background thread."""
        if self.is_collecting:
            logger.warning("Collection already in progress")
            return
        
        print(f"🔄 Starting metrics collection (interval: {self.collection_interval}s)")
        self.is_collecting = True
        self.metrics_history.clear()
        
        # Start background thread
        self.collection_thread = threading.Thread(
            target=self._collect_metrics_loop,
            daemon=True  # Thread dies when main program ends
        )
        self.collection_thread.start()
    
    def stop_collection(self):
        """Stop collecting system metrics."""
        if not self.is_collecting:
            return
        
        print(f"⏹️ Stopping metrics collection")
        self.is_collecting = False
        
        if self.collection_thread and self.collection_thread.is_alive():
            self.collection_thread.join(timeout=2.0)
        
        print(f"📊 Collected {len(self.metrics_history)} metric samples")
    
    def _collect_metrics_loop(self):
        """Background thread loop for metrics collection."""
        while self.is_collecting:
            try:
                metrics = self._capture_system_snapshot()
                self.metrics_history.append(metrics)
            except Exception as e:
                logger.error(f"Error collecting metrics: {e}")
            
            time.sleep(self.collection_interval)
    
    def _capture_system_snapshot(self) -> SystemMetrics:
        """
        Capture a single snapshot of system metrics.
        
        WHAT IT MEASURES:
        1. CPU usage across all cores
        2. RAM usage (used vs total)
        3. GPU utilization (if available)
        4. GPU memory usage (if available)
        5. GPU temperature (if available)
        """
        
        # CPU and memory metrics (always available)
        cpu_percent = psutil.cpu_percent(interval=None)  # Don't block
        memory = psutil.virtual_memory()
        
        # GPU metrics (if available)
        gpu_util = 0.0
        gpu_mem_used = 0.0
        gpu_mem_total = 0.0
        gpu_temp = 0.0
        
        # Try GPUtil first (simpler but less detailed)
        if GPU_AVAILABLE:
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]  # Use first GPU
                    gpu_util = gpu.load * 100  # Convert to percentage
                    gpu_mem_used = gpu.memoryUsed
                    gpu_mem_total = gpu.memoryTotal
                    gpu_temp = gpu.temperature
            except Exception as e:
                logger.debug(f"GPUtil error: {e}")
        
        # Try pynvml for more detailed GPU info
        if NVML_AVAILABLE and (gpu_util == 0 or gpu_mem_used == 0):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                
                # Get utilization
                util_rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_util = util_rates.gpu
                
                # Get memory info
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                gpu_mem_used = mem_info.used / (1024**2)  # Convert to MB
                gpu_mem_total = mem_info.total / (1024**2)
                
                # Get temperature
                gpu_temp = pynvml.nvmlDeviceGetTemperature(
                    handle, 
                    pynvml.NVML_TEMPERATURE_GPU
                )
            except Exception as e:
                logger.debug(f"pynvml error: {e}")
        
        return SystemMetrics(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_used_mb=memory.used / (1024**2),
            memory_percent=memory.percent,
            gpu_utilization=gpu_util,
            gpu_memory_used_mb=gpu_mem_used,
            gpu_memory_total_mb=gpu_mem_total,
            gpu_temperature=gpu_temp
        )
    
    def get_average_metrics(self) -> Dict[str, float]:
        """
        Calculate average metrics from collection history.
        
        RETURNS:
        Dictionary with statistics for each metric:
        - avg_*: Average value
        - max_*: Maximum value
        - min_*: Minimum value  
        - std_*: Standard deviation (how much it varies)
        """
        if not self.metrics_history:
            return {}
        
        # Convert to list of dictionaries for easier processing
        metrics_dicts = [asdict(m) for m in self.metrics_history]
        avg_metrics = {}
        
        # Calculate statistics for each numeric field
        for key in metrics_dicts[0].keys():
            if key != 'timestamp':  # Skip timestamp
                values = [m[key] for m in metrics_dicts]
                avg_metrics[f"avg_{key}"] = np.mean(values)
                avg_metrics[f"max_{key}"] = np.max(values)
                avg_metrics[f"min_{key}"] = np.min(values)
                avg_metrics[f"std_{key}"] = np.std(values)
        
        return avg_metrics
    
    def measure_inference_performance(
        self, 
        model_fn, 
        input_data, 
        num_warmup: int = 10,
        num_iterations: int = 100
    ) -> PerformanceMetrics:
        """
        Measure detailed inference performance of a model.
        
        PARAMETERS:
        model_fn: Function that runs the model (e.g., lambda: model(input))
        input_data: Data to run through the model
        num_warmup: Warmup runs (not measured)
        num_iterations: Measured runs for statistics
        
        RETURNS:
        PerformanceMetrics with detailed timing analysis
        """
        
        print(f"🔄 Measuring inference performance...")
        print(f"   Warmup: {num_warmup} iterations")
        print(f"   Measured: {num_iterations} iterations")
        
        # Warmup phase (let GPU/CPU get ready)
        print(f"   🔥 Warming up...")
        for i in range(num_warmup):
            _ = model_fn()
            if i % max(1, num_warmup // 4) == 0:
                print(f"      Warmup: {i+1}/{num_warmup}")
        
        # Measure first inference (cold start)
        print(f"   ❄️ Measuring cold start...")
        start_time = time.perf_counter()
        _ = model_fn()
        first_inference_ms = (time.perf_counter() - start_time) * 1000
        
        # Measure multiple inferences with system monitoring
        print(f"   ⏱️ Measuring {num_iterations} iterations...")
        inference_times = []
        
        with self.collect_system_metrics():
            for i in range(num_iterations):
                start_time = time.perf_counter()
                output = model_fn()
                end_time = time.perf_counter()
                
                inference_time = (end_time - start_time) * 1000  # Convert to ms
                inference_times.append(inference_time)
                
                # Progress update
                if i % max(1, num_iterations // 10) == 0:
                    print(f"      Progress: {i+1}/{num_iterations}")
        
        # Calculate statistics
        inference_times = np.array(inference_times)
        
        # Determine batch size
        if hasattr(input_data, 'size'):
            batch_size = input_data.size(0)
        elif isinstance(input_data, dict) and 'input_ids' in input_data:
            batch_size = input_data['input_ids'].size(0)
        else:
            batch_size = 1
        
        avg_latency = np.mean(inference_times)
        total_samples = batch_size * num_iterations
        total_time_sec = np.sum(inference_times) / 1000
        throughput = total_samples / total_time_sec
        
        performance_metrics = PerformanceMetrics(
            latency_ms=avg_latency,
            throughput_samples_sec=throughput,
            model_loading_time_ms=0.0,  # Would need to be measured separately
            first_inference_ms=first_inference_ms,
            avg_inference_ms=np.mean(inference_times),
            std_inference_ms=np.std(inference_times),
            p50_inference_ms=np.percentile(inference_times, 50),
            p95_inference_ms=np.percentile(inference_times, 95),
            p99_inference_ms=np.percentile(inference_times, 99)
        )
        
        print(f"   ✅ Performance measurement complete!")
        print(f"      Average latency: {avg_latency:.2f}ms")
        print(f"      Throughput: {throughput:.1f} samples/sec")
        print(f"      P95 latency: {performance_metrics.p95_inference_ms:.2f}ms")
        
        return performance_metrics
    
    def export_metrics(self, filepath: str):
        """Export collected metrics to JSON file."""
        data = {
            "collection_info": {
                "interval_seconds": self.collection_interval,
                "total_samples": len(self.metrics_history),
                "duration_seconds": (
                    self.metrics_history[-1].timestamp - self.metrics_history[0].timestamp
                ) if len(self.metrics_history) > 1 else 0
            },
            "system_metrics": [asdict(m) for m in self.metrics_history],
            "summary_statistics": self.get_average_metrics()
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"📁 Metrics exported to: {filepath}")

