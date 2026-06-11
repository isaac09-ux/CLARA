import sys
import types
import torch
import numpy as np

def install_triton_stub():
    """
    Instala un mock ultra-robusto de Triton para engañar a Meta SAM 3.1 en Windows.
    Utiliza una jerarquía de paquetes real vinculada por atributos.
    """
    
    def register_pkg(name):
        m = types.ModuleType(name)
        m.__path__ = []
        sys.modules[name] = m
        return m

    # 1. Crear jerarquía base
    triton = register_pkg("triton")
    tl = register_pkg("triton.language")
    tc = register_pkg("triton.compiler")
    tcc = register_pkg("triton.compiler.compiler")
    tb = register_pkg("triton.backends")
    tbc = register_pkg("triton.backends.compiler")
    tld = register_pkg("triton.language.dtype")

    # 2. Vincular atributos (Crucial para import triton.compiler.compiler)
    triton.language = tl
    triton.compiler = tc
    tc.compiler = tcc
    triton.backends = tb
    tb.compiler = tbc
    tl.dtype = tld

    # 3. Inyectar tipos y decoradores
    for attr in ["float32", "float16", "int32", "int64"]:
        setattr(tl, attr, getattr(torch, attr, None))

    class MockType:
        def __getitem__(self, *args): return self
        def __call__(self, *args, **kwargs): return self
    
    tl.constexpr = MockType()
    tl.program_id = lambda *args, **kwargs: 0
    tl.range = range
    tl.arange = np.arange
    
    triton.jit = lambda *args, **kwargs: (args[0] if args and callable(args[0]) else (lambda x: x))
    triton.autotune = lambda *args, **kwargs: (lambda x: x)
    triton.heuristics = lambda *args, **kwargs: (lambda x: x)

    print("[triton-stub] Jerarquia vinculada instalada.")

if __name__ == "__main__":
    install_triton_stub()
    import triton.compiler.compiler
    print("Test Import: OK")
