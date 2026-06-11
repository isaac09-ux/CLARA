import sys
import os
import types
import torch
import gc
from pathlib import Path
from unittest.mock import MagicMock
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors.torch import load_file, safe_open

def setup_stubs():
    for mod_name in ["decord", "lmdb", "peft"]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__spec__ = types.SimpleNamespace(origin="stub", loader=None, submodule_search_locations=None, name=mod_name, parent=None)
            if mod_name == "peft":
                m.LoraConfig = MagicMock
                m.get_peft_model = lambda model, config: model
            sys.modules[mod_name] = m
            print(f"[stub] {mod_name} active")

def sequential_load(model_path):
    setup_stubs()
    model_dir = Path(model_path).absolute()
    sys.path.insert(0, str(model_dir))
    
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = getattr(torch, 'float8_e4m3fn', torch.float16)

    from transformers import AutoConfig, AutoTokenizer, AutoProcessor, AutoModel
    
    print("1. Loading Tokenizer/Processor/Config...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    
    print("2. Initializing skeleton on META device (0 bytes RAM)...")
    with init_empty_weights():
        model = AutoModel.from_config(config, trust_remote_code=True)
    
    # Identify shards
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    
    print("3. Sequential Weight Streaming (Key-by-Key)...")
    for shard_name in shards:
        shard_path = model_dir / shard_name
        print(f"   Processing {shard_name}...")
        
        # Use safe_open to stream keys without loading the whole file
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                # Cast to bfloat16 on the fly to save space
                tensor = tensor.to(torch.bfloat16)
                
                # Move to the real model
                set_module_tensor_to_device(model, key, device="cpu", value=tensor)
                
                # Cleanup reference immediately
                del tensor
        
        print(f"   ✓ Shard {shard_name} streamed.")
        gc.collect()

    print("4. Finalizing model...")
    model.eval()
    print("✓ Model activated and ready in RAM!")
    return model, tokenizer, processor

def test_inference(model, tokenizer, processor):
    print("5. Testing minimal inference...")
    from PIL import Image
    import numpy as np
    dummy_img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    question = "What are the bounding boxes of [volleyball court baseline]?"
    messages = [{"role": "user", "content": [{"type": "image", "image": dummy_img}, {"type": "text", "text": question}]}]
    full_text = processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, _ = processor.process_vision_info(messages)
    inputs = processor(text=[full_text], images=images, return_tensors="pt")
    
    # Ensure inputs match model dtype
    pixel_values = inputs["pixel_values"].to(torch.bfloat16)
    
    with torch.no_grad():
        resp = model.generate(
            pixel_values=pixel_values,
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_grid_hws=inputs.get("image_grid_hws"),
            tokenizer=tokenizer,
            max_new_tokens=20,
            use_cache=True,
            generation_mode="hybrid",
            verbose=False
        )
    print(f"✓ Inference successful! Result: {resp}")

if __name__ == "__main__":
    try:
        m, t, p = sequential_load("./LocateAnything-3B")
        test_inference(m, t, p)
        print("\nSUCCESS: Sequential Activation Certified.")
    except Exception as e:
        print(f"\n❌ Failed: {e}")
        import traceback
        traceback.print_exc()
