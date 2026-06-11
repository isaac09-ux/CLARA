import os
from pathlib import Path
import re

def find_hardcoded_cuda(root_dir):
    pattern1 = re.compile(r'device\s*=\s*["\']cuda["\']')
    pattern2 = re.compile(r'\.to\(["\']cuda["\']\)')
    
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            if f.endswith('.py'):
                p = Path(root) / f
                try:
                    content = p.read_text(encoding='utf-8')
                    if pattern1.search(content) or pattern2.search(content):
                        print(f"CUDA found in: {p}")
                except:
                    pass

if __name__ == "__main__":
    find_hardcoded_cuda("sam3")
