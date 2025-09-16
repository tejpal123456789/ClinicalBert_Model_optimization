
# test_clinicalbert_base.py
"""
Test script for the ClinicalBERT base model
Run this to test your src/models/clinicalbert_base.py file
"""

import sys
import os
import torch
import time

# Add the project root to Python path so we can import our modules
#sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_clinicalbert_basic():
    """Test basic functionality of ClinicalBERT base model"""
    
    print("🧪 TESTING CLINICALBERT BASE MODEL")
    print("=" * 50)
    
    try:
        # Import your ClinicalBERT class
        from clinicalbert_base import ClinicalBERTBase
        print("✅ Successfully imported ClinicalBERTBase")
        
        # Test 1: Model Initialization
        print("\n📋 TEST 1: Model Initialization")
        print("-" * 30)
        
        print("🔄 Loading ClinicalBERT model...")
        model = ClinicalBERTBase(
            model_name="emilyalsentzer/Bio_ClinicalBERT",
            num_labels=2,
            max_length=256  # Smaller for faster testing
        )
        print("✅ Model loaded successfully!")
        
        # Get model info
        info = model.get_model_info()
        print(f"\n📊 MODEL INFORMATION:")
        for key, value in info.items():
            if isinstance(value, int):
                print(f"   {key}: {value:,}")
            elif isinstance(value, float):
                print(f"   {key}: {value:.2f}")
            else:
                print(f"   {key}: {value}")
        
        # Test 2: Text Encoding
        print(f"\n📋 TEST 2: Text Encoding")
        print("-" * 30)
        
        # Sample clinical texts
        test_texts = [
            "Patient presents with chest pain and shortness of breath.",
            "Physical examination reveals normal vital signs and stable condition.",
            "Emergency surgery required for acute appendicitis with complications.",
            "Laboratory results show elevated troponin levels consistent with MI.",
            "Patient reports significant improvement after medication adjustment."
        ]
        
        print(f"📝 INPUT TEXTS ({len(test_texts)} samples):")
        for i, text in enumerate(test_texts, 1):
            print(f"   {i}. {text}")
        
        # Encode the texts
        print(f"\n🔄 Encoding texts...")
        start_time = time.time()
        encoding = model.encode_text(test_texts)
        encoding_time = (time.time() - start_time) * 1000
        
        print(f"✅ Encoding completed in {encoding_time:.2f}ms")
        print(f"\n📊 ENCODING OUTPUT:")
        print(f"   Input IDs shape: {encoding['input_ids'].shape}")
        print(f"   Attention mask shape: {encoding['attention_mask'].shape}")
        print(f"   Token type IDs shape: {encoding.get('token_type_ids', torch.tensor([])).shape}")
        
        # Show sample tokens
        print(f"\n🔍 SAMPLE TOKENIZATION (first text):")
        first_text = test_texts[0]
        first_tokens = encoding['input_ids'][0]
        decoded_text = model.tokenizer.decode(first_tokens, skip_special_tokens=True)
        
        print(f"   Original: {first_text}")
        print(f"   Decoded:  {decoded_text}")
        print(f"   Token IDs (first 10): {first_tokens[:10].tolist()}")
        print(f"   Attention mask: {encoding['attention_mask'][0][:10].tolist()}")
        
        # Test 3: Forward Pass
        print(f"\n📋 TEST 3: Forward Pass")
        print("-" * 30)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🖥️  Using device: {device}")
        
        model.to(device)
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        print(f"🔄 Running forward pass...")
        start_time = time.time()
        
        model.eval()
        with torch.no_grad():
            outputs = model.forward(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        forward_time = (time.time() - start_time) * 1000
        
        print(f"✅ Forward pass completed in {forward_time:.2f}ms")
        print(f"\n📊 FORWARD PASS OUTPUT:")
        print(f"   Logits shape: {outputs['logits'].shape}")
        print(f"   Loss: {outputs['loss']}")
        print(f"   Sample logits (first text): {outputs['logits'][0].cpu().numpy()}")
        
        # Test 4: Predictions
        print(f"\n📋 TEST 4: Predictions")
        print("-" * 30)
        
        print(f"🔄 Making predictions...")
        start_time = time.time()
        
        predictions = model.predict(test_texts, device=str(device))
        prediction_time = (time.time() - start_time) * 1000
        
        print(f"✅ Predictions completed in {prediction_time:.2f}ms")
        
        print(f"\n📊 PREDICTION RESULTS:")
        print(f"{'#':<3} {'Prediction':<10} {'Confidence':<12} {'Text':<50}")
        print("-" * 80)
        
        for i, (pred, probs, text) in enumerate(zip(
            predictions['predictions'], 
            predictions['probabilities'],
            test_texts
        )):
            confidence = max(probs)
            label = "Abnormal" if pred == 1 else "Normal"
            short_text = text[:47] + "..." if len(text) > 50 else text
            
            print(f"{i+1:<3} {label:<10} {confidence:<12.3f} {short_text}")
        
        # Test 5: Performance Summary
        print(f"\n📋 TEST 5: Performance Summary")
        print("-" * 30)
        
        batch_size = len(test_texts)
        total_tokens = encoding['input_ids'].numel()
        
        print(f"📊 PERFORMANCE METRICS:")
        print(f"   Batch size: {batch_size}")
        print(f"   Total tokens processed: {total_tokens:,}")
        print(f"   Encoding time: {encoding_time:.2f}ms")
        print(f"   Forward pass time: {forward_time:.2f}ms")
        print(f"   Prediction time: {prediction_time:.2f}ms")
        print(f"   Total time: {encoding_time + forward_time + prediction_time:.2f}ms")
        print(f"   Throughput: {batch_size / ((encoding_time + forward_time + prediction_time) / 1000):.1f} samples/sec")
        print(f"   Tokens per second: {total_tokens / ((encoding_time + forward_time + prediction_time) / 1000):.1f}")
        
        print(f"\n🎉 ALL TESTS PASSED! ClinicalBERT base model is working correctly.")
        return True
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("💡 Make sure the file structure is correct:")
        print("   - src/models/__init__.py exists")
        print("   - src/models/clinicalbert_base.py exists")
        return False
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        print(f"💡 Error type: {type(e).__name__}")
        return False

def check_dependencies():
    """Check if all required packages are installed"""
    print("🔍 CHECKING DEPENDENCIES")
    print("=" * 30)
    
    required_packages = {
        'torch': 'PyTorch',
        'transformers': 'Hugging Face Transformers',
        'numpy': 'NumPy'
    }
    
    missing_packages = []
    
    for package, description in required_packages.items():
        try:
            __import__(package)
            print(f"✅ {description} - OK")
        except ImportError:
            print(f"❌ {description} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n💡 Install missing packages:")
        print(f"   pip install {' '.join(missing_packages)}")
        return False
    
    # Check CUDA availability
    import torch
    if torch.cuda.is_available():
        print(f"✅ CUDA - Available (Device: {torch.cuda.get_device_name()})")
    else:
        print(f"⚠️  CUDA - Not available (will use CPU)")
    
    return True

def main():
    """Main testing function"""
    print("🚀 CLINICALBERT BASE MODEL TESTING SUITE")
    print("=" * 60)
    
    # Check dependencies first
    if not check_dependencies():
        print("\n❌ Please install missing dependencies before testing.")
        return
    
    print("\n")
    
    # Run the main test
    success = test_clinicalbert_basic()
    
    if success:
        print("\n🎯 TESTING COMPLETE - SUCCESS!")
        print("🔥 Your ClinicalBERT base model is ready to use!")
    else:
        print("\n💥 TESTING FAILED")
        print("🔧 Please fix the issues and try again.")

if __name__ == "__main__":
    main()

