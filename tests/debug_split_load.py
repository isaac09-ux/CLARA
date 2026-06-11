import sys
import os
import types
import torch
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

def test_split():
    setup_stubs()
    model_dir = Path("./LocateAnything-3B").absolute()
    sys.path.append(str(model_dir))
    
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = getattr(torch, 'float8_e4m3fn', torch.float16)

    from transformers import AutoConfig
    print("Loading config...")
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    
    print("Loading Vision Model...")
    from modeling_vit import MoonVitPretrainedModel
    vision = MoonVitPretrainedModel(config.vision_config)
    print("✓ Vision model instance created")
    
    print("Loading Qwen2 Model...")
    from modeling_qwen2 import Qwen2ForCausalLM
    language = Qwen2ForCausalLM(config.text_config)
    print("✓ Language model instance created")
    
    print("Loading LocateAnything Model...")
    from modeling_locateanything import LocateAnythingForConditionalGeneration
    model = LocateAnythingForConditionalGeneration(config, vision_model=vision, language_model=language)
    print("✓ Full model instance created")
    
    # Try loading weights
    print("Loading weights into model...")
    # This is where it usually crashes
    state_dict = {}
    from safetensors.torch import load_file
    for f in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]:
        print(f" Reading {f}...")
        state_dict.update(load_file(str(model_dir / f)))
    
    print(f"✓ State dict loaded ({len(state_dict)} keys)")
    model.load_state_dict(state_dict, strict=False)
    print("✓ Weights loaded successfully!")

if __name__ == "__main__":
    try:
        test_split()
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
