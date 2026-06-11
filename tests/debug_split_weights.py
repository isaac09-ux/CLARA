import sys
import os
import types
from pathlib import Path
from unittest.mock import MagicMock
import torch

def setup_stubs():
    for mod_name in ["decord", "lmdb", "peft"]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__spec__ = types.SimpleNamespace(origin="stub", loader=None, submodule_search_locations=None, name=mod_name, parent=None)
            if mod_name == "peft":
                m.LoraConfig = MagicMock
                m.get_peft_model = lambda model, config: model
            sys.modules[mod_name] = m

def test_vision():
    setup_stubs()
    model_dir = Path("./LocateAnything-3B").absolute()
    sys.path.append(str(model_dir))
    
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    
    print("Loading Vision Model weights...")
    from modeling_vit import MoonVitPretrainedModel
    model = MoonVitPretrainedModel(config.vision_config)
    # Vision weights are usually in shard 1 or 2
    from safetensors.torch import load_file
    state_dict = load_file(str(model_dir / "model-00001-of-00002.safetensors"))
    vision_state = {k.replace("vision_model.", ""): v for k, v in state_dict.items() if k.startswith("vision_model.")}
    print(f"✓ Found {len(vision_state)} vision keys")
    model.load_state_dict(vision_state, strict=False)
    print("✓ Vision weights loaded!")

def test_lang():
    setup_stubs()
    model_dir = Path("./LocateAnything-3B").absolute()
    sys.path.append(str(model_dir))
    
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    
    print("Loading Language Model weights...")
    from modeling_qwen2 import Qwen2ForCausalLM
    model = Qwen2ForCausalLM(config.text_config)
    from safetensors.torch import load_file
    state_dict = load_file(str(model_dir / "model-00002-of-00002.safetensors"))
    lang_state = {k.replace("language_model.", ""): v for k, v in state_dict.items() if k.startswith("language_model.")}
    print(f"✓ Found {len(lang_state)} lang keys")
    model.load_state_dict(lang_state, strict=False)
    print("✓ Language weights loaded!")

if __name__ == "__main__":
    if "vision" in sys.argv:
        test_vision()
    else:
        test_lang()
