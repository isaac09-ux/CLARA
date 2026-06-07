import os
from google import genai

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    print("❌ Error: GEMINI_API_KEY no está configurada en las variables de entorno.")
else:
    try:
        client = genai.Client(api_key=api_key)
        print("🔍 Listando modelos disponibles...")
        for model in client.models.list():
            # En la nueva SDK es supported_methods, no supported_generation_methods
            methods = getattr(model, "supported_methods", "unknown")
            print(f" - {model.name} (Capacidades: {methods})")
        print("\n✅ Conexión con Gemini API exitosa.")
    except Exception as e:
        print(f"❌ Error al conectar con la API: {e}")
