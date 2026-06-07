import sys
import os
import types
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
            print(f"[stub] {mod_name} created")

def test_load():
    setup_stubs()
    import torch
    torch.set_num_threads(1) # Try to avoid threading issues
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = getattr(torch, 'float8_e4m3fn', torch.float16)

    try:
        from transformers import AutoModel, AutoProcessor, AutoTokenizer
        model_id = str(Path("./LocateAnything-3B").absolute())

        print(f"Loading processor from {model_id}...")
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        print("[info] Processor loaded")

        print(f"Loading model (Step 1: Init)...")
        model = AutoModel.from_pretrained(
            model_id, 
            trust_remote_code=True, 
            torch_dtype=torch.bfloat16, # Use bfloat16 to save RAM
            low_cpu_mem_usage=True
        )


        print(f"Moving to eval...")
        model.eval()
        print("[info] Model loaded successfully!")

        # Test generation
        print("Testing generation...")
        import numpy as np
        from PIL import Image
        dummy_img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
        question = "What are the bounding boxes of [volleyball court baseline]?"
        messages = [{"role": "user", "content": [{"type": "image", "image": dummy_img}, {"type": "text", "text": question}]}]
        full_text = processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = processor.process_vision_info(messages)
        inputs = processor(text=[full_text], images=images, videos=videos, return_tensors="pt")
        
        resp = model.generate(
            pixel_values=inputs["pixel_values"],
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_grid_hws=inputs.get("image_grid_hws"),
            tokenizer=processor.tokenizer,
            max_new_tokens=20,
            use_cache=True,
            generation_mode="hybrid",
            verbose=False
        )
        print(f"[info] Generation successful! Response: {resp}")
        return True
    except Exception as e:
        print(f"[error] Failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    if test_load():
        print("\nSUCCESS")
    else:
        print("\nFAILURE")
        sys.exit(1)
