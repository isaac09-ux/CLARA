import sys
import os
from pathlib import Path
from transformers import AutoConfig

# Setup path
model_dir = Path("./LocateAnything-3B").absolute()
sys.path.append(str(model_dir))

try:
    print(f"Loading config from {model_dir}...")
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    print("✓ Config loaded")
    print(config)
except Exception as e:
    print(f"❌ Failed: {e}")
    import traceback
    traceback.print_exc()
