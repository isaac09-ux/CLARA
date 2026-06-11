import sys
import os
import types
from pathlib import Path
from unittest.mock import MagicMock
import torch
from PIL import Image

# 1. SETUP STUBS
def setup_stubs():
    for mod_name in ["decord", "lmdb", "peft"]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__spec__ = types.SimpleNamespace(origin="stub", loader=None, submodule_search_locations=None, name=mod_name, parent=None)
            if mod_name == "peft":
                m.LoraConfig = MagicMock
                m.get_peft_model = lambda model, config: model
            sys.modules[mod_name] = m

class LocateAnythingWorker:
    def __init__(self, model_path: str, device: str = "cpu", dtype=torch.float16):
        from transformers import AutoConfig, AutoTokenizer, AutoProcessor, AutoModel
        from accelerate import init_empty_weights, load_checkpoint_and_dispatch
        import gc
        self.device = device
        self.dtype = dtype

        print("Loading tokenizer and processor...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

        print("Initializing empty model on meta device...")
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

        # Ensure we have the local path added for custom code
        sys.path.insert(0, model_path)

        with init_empty_weights():
            # This creates the structure in RAM but with 0 values/size
            self.model = AutoModel.from_config(config, trust_remote_code=True)

        print("Dispatching weights with aggressive offloading...")
        offload_dir = "offload_nvidia"
        os.makedirs(offload_dir, exist_ok=True)

        # This will load the shards and put them on CPU or Disk as needed
        # It's much more memory-stable than from_pretrained
        self.model = load_checkpoint_and_dispatch(
            self.model,
            checkpoint=model_path,
            device_map="auto",
            offload_folder=offload_dir,
            dtype=dtype
        ).eval()

        print("✓ Model dispatched and ready")
        gc.collect()

    @torch.no_grad()
    def predict(self, image: Image.Image, question: str):
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
        text = self.processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos, return_tensors="pt").to(self.device)

        pixel_values = inputs["pixel_values"].to(self.dtype)
        input_ids = inputs["input_ids"]
        image_grid_hws = inputs.get("image_grid_hws", None)

        response = self.model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"],
            image_grid_hws=image_grid_hws,
            tokenizer=self.tokenizer,
            max_new_tokens=256,
            use_cache=True,
            generation_mode="hybrid",
            verbose=False
        )
        return response

if __name__ == "__main__":
    setup_stubs()
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = getattr(torch, 'float8_e4m3fn', torch.float16)

    model_dir = str(Path("./LocateAnything-3B").absolute())
    try:
        worker = LocateAnythingWorker(model_dir)
        print("✓ Worker created successfully!")
        
        # Test a small image
        dummy_img = Image.new("RGB", (224, 224))
        res = worker.predict(dummy_img, "Locate the volleyball court baseline.")
        print(f"✓ Prediction: {res}")
    except Exception as e:
        print(f"❌ Failed: {e}")
        import traceback
        traceback.print_exc()
