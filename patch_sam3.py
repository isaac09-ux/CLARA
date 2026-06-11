import os
import re
from pathlib import Path

def patch_sam3_for_cpu(root_dir):
    # Patrones para buscar hardcoding de CUDA
    replacements = [
        (re.compile(r'device\s*=\s*["\']cuda["\']'), 'device="cuda" if torch.cuda.is_available() else "cpu"'),
        (re.compile(r'\.to\(["\']cuda["\']\)'), '.to("cuda" if torch.cuda.is_available() else "cpu")'),
        (re.compile(r'device_type\s*=\s*["\']cuda["\']'), 'device_type="cuda" if torch.cuda.is_available() else "cpu"'),
    ]
    
    print(f"🛠 [patcher] Iniciando saneamiento de {root_dir}...")
    
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            if f.endswith('.py'):
                p = Path(root) / f
                try:
                    content = p.read_text(encoding='utf-8')
                    new_content = content
                    for pattern, replacement in replacements:
                        new_content = pattern.sub(replacement, new_content)
                    
                    if new_content != content:
                        print(f"  ✓ Patcheado: {p}")
                        p.write_text(new_content, encoding='utf-8')
                except Exception as e:
                    print(f"  ❌ Error en {p}: {e}")

if __name__ == "__main__":
    patch_sam3_for_cpu("sam3")
    print("🏁 [patcher] Repositorio SAM3 saneado para ejecución en CPU.")
