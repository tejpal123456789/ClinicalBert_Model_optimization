# 🚀 Quick Start Guide

## Get Started in 5 Minutes

### 1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

### 2. **Run Basic Benchmark**
```bash
python demo_simple.py
```

### 3. **View Results**
```bash
# Check results
cat results/simple_benchmark_results.txt

# Start TensorBoard
tensorboard --logdir=results/logs/tensorboard --port=6006
# Open http://localhost:6006 in your browser
```

### 4. **Run Comprehensive Benchmark**
```bash
python demo_fixed.py
```

### 5. **Compare Optimized Models**
```bash
python demo_comprehensive.py
```

## Expected Output

```
✅ Simple benchmark completed successfully!
Model loaded. Vocabulary size: 28996
Model parameters: 108,311,810
Testing batch_size=1, seq_length=128
✅ Success! Inference time: 0.301s
Testing batch_size=2, seq_length=128
✅ Success! Inference time: 0.069s
```

## What You'll See

- **Performance Metrics**: Inference times, memory usage
- **Model Comparison**: Baseline vs optimized models
- **TensorBoard Visualizations**: Detailed performance analysis
- **CSV Reports**: Structured benchmark data

## Next Steps

1. **Explore TensorBoard**: Visualize performance data
2. **Try Different Configurations**: Modify batch sizes and sequence lengths
3. **Deploy Models**: Use Docker or Kubernetes for production
4. **Optimize Further**: Experiment with different optimization techniques

## Troubleshooting

**Memory Issues?**
```bash
export BATCH_SIZE=1
export DEVICE=cpu
```

**TensorBoard Not Loading?**
```bash
tensorboard --logdir=results/logs/tensorboard --port=6007
```

**Model Loading Errors?**
```bash
rm -rf ~/.cache/huggingface/
pip install --upgrade transformers
```
