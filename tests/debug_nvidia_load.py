import sys
import os
import types
from pathlib import Path
from unittest.mock import MagicMock

# 1. SETUP STUBS BEFORE ANY MODEL IMPORTS
def setup_stubs():
    for mod_name in ["decord", "lmdb", "peft"]:
        if mod_name not in sys.modules:
            # Create a real-looking module object
            m = types.ModuleType(mod_name)
            # Add __spec__ to satisfy importlib/transformers inspection
            m.__spec__ = types.SimpleNamespace(
                origin="stub", 
                loader=None, 
                submodule_search_locations=None,
                name=mod_name,
                parent=None
            )
            # Add required attributes
            if mod_name == "peft":
                m.LoraConfig = MagicMock
                m.get_peft_model = lambda model, config: model
            
            sys.modules[mod_name] = m
            print(f"✓ Stubbed {mod_name}")

def test_load():
    setup_stubs()
    
    # We DO NOT manually add to sys.path or import custom classes
    # transformers will handle it via trust_remote_code
    
    import torch
    # Monkey-patch float8
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = getattr(torch, 'float8_e4m3fn', torch.float16)

    try:
        from transformers import AutoModel, AutoProcessor
        
        model_id = str(Path("./LocateAnything-3B").absolute())
        print(f"Loading processor from {model_id}...")
        # trust_remote_code is essential here
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        print("✓ Processor loaded")
        
        print(f"Loading model (this might take a moment)...")
        model = AutoModel.from_pretrained(
            model_id, 
            trust_remote_code=True,
            torch_dtype=torch.float32 
        ).eval()
        print("✓ Model loaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Failed to load: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    if test_load():
        print("\nSUCCESS: NVIDIA LocateAnything is ready.")
    else:
        print("\nFAILURE: Still unable to load.")
        sys.exit(1)
