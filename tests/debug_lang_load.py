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

def test_language_only():
    setup_stubs()
    model_dir = Path("./LocateAnything-3B").absolute()
    sys.path.append(str(model_dir))
    
    from transformers import AutoConfig
    print("Loading config...")
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    
    print("Loading Qwen2 Model weights...")
    from modeling_qwen2 import Qwen2ForCausalLM
    model = Qwen2ForCausalLM(config.text_config)
    print("✓ Model instance created")
    
    # Try loading language weights
    print("Loading language weights...")
    from safetensors.torch import load_file
    # LocateAnything language weights are in the main safetensors
    state_dict = load_file(str(model_dir / "model-00002-of-00002.safetensors"))
    # Filter only language model keys
    lang_state_dict = {k.replace("language_model.", ""): v for k, v in state_dict.items() if k.startswith("language_model.")}
    print(f"✓ Found {len(lang_state_dict)} language keys")
    model.load_state_dict(lang_state_dict, strict=False)
    print("✓ Language weights loaded!")

if __name__ == "__main__":
    test_language_only()
