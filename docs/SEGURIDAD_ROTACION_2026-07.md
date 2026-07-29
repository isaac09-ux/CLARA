# Rotación de secretos post-León (2026-07-29)

Contexto: TODAS las keys de julio viajaron por chat en algún momento, y
esta casa ya vivió un RAT (~2026-06). Barrido ejecutado hoy; la rotación
de credenciales requiere las cuentas de Isaac (checklist abajo).

## Barrido ejecutado (Claude, 2026-07-29)

- **gitleaks 8.30.1 sobre 280 commits: "no leaks"... y MINTIÓ** — el
  grep manual encontró la key VIEJA de OpenRouter en la historia (commit
  a649499, scratchpad/contraplan_adversarial.py, fallback hardcodeado).
  Lección: gitleaks no tiene regla para el formato `sk-or-v1-*` — los
  verificadores también se auditan. El barrido válido es gitleaks +
  grep manual de los prefijos conocidos (`sk-or-v1-`, `AIza`, `sk-sp-`,
  `AQ.Ab8`).
- HEAD limpiado: contraplan_adversarial.py ya lee del registro (patrón
  `_key_registro`); piloto_analista.py y careo_narradores.py (no
  commiteados) también purgados.
- Las keys ACTIVAS no aparecen en ningún archivo del repo ni del disco
  de CLARA (viven solo en registro HKCU\Environment). Verificado.
- El repo es PRIVADO — la exposición de la key vieja en historia es de
  bajo riesgo, y la mitigación correcta es REVOCARLA, no reescribir
  historia.

## Checklist de Isaac (requiere tus logins — ~15 min)

1. **OpenRouter** (openrouter.ai → Keys):
   - REVOCAR la key vieja `sk-or-v1-eb1bef...` (está en la historia git;
     le quedan $0.27 — pérdida nula).
   - Rotar la key actual (viajó por chat): crear nueva, pasármela, yo
     actualizo el registro y pruebo.
2. **Google AI Studio** (aistudio.google.com → API keys): rotar
   GEMINI_API_KEY. OJO: los créditos expiran ~2026-08-03 — si rotar
   cuesta los créditos, mejor DEJARLA MORIR el 03 y crear nueva después
   (decisión tuya; la ola de etiquetado la usa esta semana).
3. **Alibaba Token Plan**: rotar `sk-sp-...` (consola de Model Studio).
4. **Xiaomi MiMo** (mimo.mi.com): rotar LUCIA_LLM_API_KEY; de paso
   cobrar los créditos gratis del programa Orbit.
5. **GitHub**: `gh auth status` — si el token es clásico y viejo,
   regenerar.

Cuando me pases cada key nueva la instalo en HKCU\Environment, verifico
con una llamada de $0.001 y borro la vieja del registro. Las keys nunca
se pegan en archivos del repo — patrón `_key_registro` obligatorio.
