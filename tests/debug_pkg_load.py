import sys
import os
import types
import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

def setup_stubs():
    for mod_name in ["decord", "lmdb", "peft"]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__spec__ = types.SimpleNamespace(origin="stub", loader=None, submodule_search_locations=None, name=mod_name, parent=None)
            if mod_name == "peft":
                m.LoraConfig = MagicMock
                m.get_peft_model = lambda model, config: model
            sys.modules[mod_name] = m

def load_local_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def test_load():
    setup_stubs()
    model_dir = Path("./LocateAnything-3B").absolute()
    
    # We create a dummy package to host the local modules
    # This allows relative imports to work
    pkg_name = "local_nvidia"
    pkg_path = model_dir / "__init__.py"
    if not pkg_path.exists():
        pkg_path.touch()
    
    # Add parent of model_dir to sys.path
    sys.path.insert(0, str(model_dir.parent))
    
    # Now we can import the model using the folder name as package
    folder_name = model_dir.name
    
    import torch
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = getattr(torch, 'float8_e4m3fn', torch.float16)

    try:
        print(f"Importing from {folder_name}...")
        # Use import_module to trigger relative imports correctly
        mod_modeling = importlib.import_module(f"{folder_name}.modeling_locateanything")
        mod_processor = importlib.import_module(f"{folder_name}.processing_locateanything")
        
        LocateAnythingForConditionalGeneration = mod_modeling.LocateAnythingForConditionalGeneration
        LocateAnythingProcessor = mod_processor.LocateAnythingProcessor
        
        print("✓ Imports successful")
        
        model_id = str(model_dir)
        print(f"Loading processor...")
        processor = LocateAnythingProcessor.from_pretrained(model_id, trust_remote_code=True)
        print("✓ Processor loaded")
        
        print(f"Loading model (Step 1: Init)...")
        # Initialize with config only to test logic
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        model = LocateAnythingForConditionalGeneration(config)
        print("✓ Model instance created")
        
        return True
    except Exception as e:
        print(f"❌ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_load()
