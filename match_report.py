#!/usr/bin/env python3
"""
match_report.py — Generador de reportes de voleibol CLARA.
Toma el JSON de salida de lucia_pipeline.py (o clara.py) y genera un reporte HTML limpio.

Dos modos:
  1. NORMAL: Enfocado en "Las Chispas" (métricas de jugadoras, saltos, toques).
  2. SCOUTING: Comparativa Team A vs Team B (métricas por lado, flags tácticos).

Paleta: Negro profundo (#0a0a0a), Hueso (#e8e0d0), Oxblood (#a52828).
"""

import json
import argparse
import sys
import base64
import io
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
from scipy.stats import gaussian_kde

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

# Consolas Windows (cp1252) revientan al imprimir ✓ con UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def img_to_base64(img_path):
    """Convierte una imagen en disco a base64 para embeber en HTML."""
    if not img_path or not Path(img_path).exists():
        return ""
    with open(img_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        return f"data:image/png;base64,{encoded_string}"

def _identity_label(track_entry: dict) -> str:
    """Extrae etiqueta legible de identidad: '#10 Maria', '#10', o '#track_id'.

    La identidad que produce jersey_id.resolve() es un dict {number, name, ...},
    NO un string. Esta helper lo normaliza a un string comparable y legible.
    """
    identity = track_entry.get("identity")
    if isinstance(identity, dict):
        num = identity.get("number")
        name = identity.get("name")
        if num and name:
            return f"#{num} {name}"
        if num:
            return f"#{num}"
    if identity and isinstance(identity, str):
        return identity
    tid = track_entry.get("id")
    return f"#{tid}" if tid is not None else "?"


def _real_jump_metric(track_entry: dict):
    """Devuelve medición real de salto si existe; jamás fabrica Jump Index desde torso_lean."""
    val = track_entry.get("jump_index")
    if isinstance(val, (int, float)) and np.isfinite(val):
        return float(val)
    return None


def generate_player_bars(tracks, categoria_hex):
    """Genera gráfico de barras horizontales con Plotly."""
    if go is None:
        return "<p style='padding:20px; color:var(--bone-dim);'>Gráfico interactivo omitido (plotly no instalado).</p>"
    players = []
    jump_indices = []
    distances = []
    speeds = []
    has_real_jumps = False

    for t in sorted(tracks, key=lambda x: _identity_label(x)):
        dorsal = _identity_label(t)
        players.append(dorsal)

        ji = _real_jump_metric(t)
        if ji is not None:
            has_real_jumps = True
        jump_indices.append(ji if ji is not None else 0.0)
        distances.append(t.get("distance_m", 0))
        speeds.append(t.get("avg_speed_m_per_s", 0))

    fig = go.Figure()
    fig.add_trace(go.Bar(y=players, x=distances, name='Distancia (m)',
                         orientation='h', marker_color=categoria_hex))
    fig.add_trace(go.Bar(y=players, x=speeds, name='Vel. Media (m/s)',
                         orientation='h', marker_color='#F0EDE3'))
    if has_real_jumps:
        fig.add_trace(go.Bar(y=players, x=jump_indices, name='Jump Index',
                             orientation='h', marker_color='#666'))

    fig.update_layout(
        barmode='group',
        paper_bgcolor='#0A0A0F',
        plot_bgcolor='#0A0A0F',
        font=dict(color='#F0EDE3', family='Barlow Condensed, sans-serif'),
        margin=dict(l=20, r=20, t=40, b=20),
        height=len(players) * 40 + 100,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig.to_html(include_plotlyjs=True, full_html=False)

def generate_rally_timeline(touches, tracks, categoria_hex):
    """Scatter plot de toques: Tiempo vs Jugadora usando Graph Objects (sin pandas)."""
    # Filtrar toques sin jugadora asignada
    valid_touches = [t for t in touches if t.get("track_id") is not None]
    
    if not valid_touches:
        return "<p style='padding:20px; color:var(--bone-dim);'>No hay datos de toques atribuidos para el timeline.</p>"
    if go is None:
        return "<p style='padding:20px; color:var(--bone-dim);'>Timeline interactivo omitido (plotly no instalado).</p>"
        
    # Mapeo id -> dorsal
    id_map = {t.get("id"): _identity_label(t) for t in tracks}
    
    fig = go.Figure()
    
    # Agrupar por tipo de toque para leyenda y símbolos (nunca asumir freeball/touch crudo)
    labels = sorted({(t.get("label") or "unclassified") for t in valid_touches})
    symbols = ['circle', 'square', 'diamond', 'cross', 'x', 'triangle-up', 'star']

    for i, label in enumerate(labels):
        label_touches = [t for t in valid_touches if (t.get("label") or "unclassified") == label]
        x = [t.get("frame", 0) for t in label_touches]
        y = [id_map.get(t.get("track_id"), f"#{t.get('track_id')}") for t in label_touches]
        
        es_label = FIVB_ES.get(label, label)
        
        fig.add_trace(go.Scatter(
            x=x, y=y, name=es_label,
            mode='markers',
            marker=dict(size=14, symbol=symbols[i % len(symbols)], line=dict(width=1, color='white')),
            text=[f"Frame: {f}" for f in x],
            hoverinfo='text+name+y'
        ))

    fig.update_layout(
        paper_bgcolor='#0A0A0F',
        plot_bgcolor='#0A0A0F',
        title=dict(text="Timeline de Toques en Rallies", font=dict(size=20)),
        font=dict(color='#F0EDE3', family='Barlow Condensed, sans-serif'),
        xaxis=dict(title="Frame / Tiempo", gridcolor='#2A2A2F', zeroline=False),
        yaxis=dict(title="Jugadora", gridcolor='#2A2A2F', zeroline=False),
        margin=dict(l=20, r=20, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig.to_html(include_plotlyjs=False, full_html=False)

# Traducciones FIVB
FIVB_ES = {
    "serve": "Saque",
    "reception": "Recepción",
    "set": "Colocada",
    "attack": "Ataque",
    "block": "Bloqueo",
    "dig": "Defensa",
    "freeball": "Freeball",
    "unclassified": "Sin clasificar",
    "touch": "Sin clasificar",
}

CATEGORIAS = {
    "centellas":  {"externo": None,              "hex": "#E9A60C", "logo": "#0A0A0F"},
    "minis":      {"externo": "Minis",           "hex": "#11A4D4", "logo": "#F0EDE3"},
    "chispitas":  {"externo": "Chispitas",       "hex": "#E24312", "logo": "#F0EDE3"},
    "ambicion":   {"externo": "Chispas Verdes",  "hex": "#12BA45", "logo": "#0A0A0F"},
    "filo":       {"externo": "Chispas Moradas", "hex": "#7620DF", "logo": "#F0EDE3"},
    "guia":       {"externo": "Chispas Rosas",   "hex": "#F0006C", "logo": "#F0EDE3"},
}

def draw_court(ax, categoria_hex="#C9A84C", court_l=18.0, net_y=None,
               half_court=False):
    """
    Dibuja una cancha de voleibol FIVB en METROS (9 × court_l) en un Axes.
    Soporta MEDIA cancha (9×9, red en un borde) y COMPLETA (9×18, red al centro);
    antes hardcodeaba 18 m y los datos de minivoleibol colapsaban en el fondo.
    """
    bg_color = "#0A0A0F"
    line_color = "#F0EDE3"

    ax.set_facecolor(bg_color)
    ax.set_xlim(-1, 10)
    ax.set_ylim(-1, court_l + 1)
    ax.set_aspect('equal')
    ax.axis('off')

    border = patches.Rectangle((-0.5, -0.5), 10, court_l + 1, linewidth=2,
                               edgecolor=categoria_hex, facecolor='none', zorder=1)
    ax.add_patch(border)
    court = patches.Rectangle((0, 0), 9, court_l, linewidth=2,
                              edgecolor=line_color, facecolor='none', zorder=2)
    ax.add_patch(court)

    # Red: completa al centro; media en el borde indicado por net_y.
    ny = float(net_y) if net_y is not None else court_l / 2.0
    ax.plot([0, 9], [ny, ny], color=line_color, linewidth=2, zorder=3)
    # Líneas de ataque a ±3 m de la red (clipeadas a la cancha).
    for ay in (ny - 3.0, ny + 3.0):
        if 0 < ay < court_l:
            ax.plot([0, 9], [ay, ay], color=line_color, linewidth=1,
                    linestyle='--', alpha=0.7, zorder=3)

    # Labels de zona (cosméticos). Completa: A (y<9) + B (y>9). Media: solo A.
    if not half_court:
        zones = {"A4": (1.5, 7.5), "A3": (4.5, 7.5), "A2": (7.5, 7.5),
                 "A5": (1.5, 3.0), "A6": (4.5, 3.0), "A1": (7.5, 3.0),
                 "B2": (1.5, 10.5), "B3": (4.5, 10.5), "B4": (7.5, 10.5),
                 "B1": (1.5, 15.0), "B6": (4.5, 15.0), "B5": (7.5, 15.0)}
    else:
        front = ny < court_l / 2.0
        fy, by = ((court_l * 0.25, court_l * 0.75) if front
                  else (court_l * 0.75, court_l * 0.25))
        zones = {"A4": (1.5, fy), "A3": (4.5, fy), "A2": (7.5, fy),
                 "A5": (1.5, by), "A6": (4.5, by), "A1": (7.5, by)}
    for label, pos in zones.items():
        ax.text(pos[0], pos[1], label, color=line_color, alpha=0.4,
                fontsize=8, ha='center', va='center', fontfamily='monospace')
    return ax

def generate_heatmap(player_data, categoria_hex="#C9A84C", player_id="unknown",
                     court_l=18.0, net_y=None, half_court=False):
    """
    Genera un heatmap de densidad de una jugadora sobre la cancha.
    player_data: lista de dicts con {'court_x', 'court_y'}.
    court_l/net_y/half_court: dimensionan la cancha (media vs completa).
    """
    xs = [p['court_x'] for p in player_data if 'court_x' in p]
    ys = [p['court_y'] for p in player_data if 'court_y' in p]

    if len(xs) < 3:
        print(f"Aviso: Datos insuficientes para heatmap de jugadora {player_id} "
              f"({len(xs)} muestras, se necesitan ≥3)")
        return None

    # Crear figura
    fig, ax = plt.subplots(figsize=(6, 10), facecolor='#0A0A0F')
    draw_court(ax, categoria_hex, court_l=court_l, net_y=net_y,
               half_court=half_court)

    # Calcular KDE
    try:
        data = np.vstack([xs, ys])
        kde = gaussian_kde(data)
        
        # Crear grid (alto = court_l real: 9 media, 18 completa)
        xi, yi = np.mgrid[0:9:100j, 0:court_l:200j]
        zi = kde(np.vstack([xi.flatten(), yi.flatten()]))
        
        # Colormap personalizado: Transparente -> Categoria
        rgb = mcolors.hex2color(categoria_hex)
        cmap = mcolors.LinearSegmentedColormap.from_list(
            'custom_cmap', 
            [(rgb[0], rgb[1], rgb[2], 0), (rgb[0], rgb[1], rgb[2], 0.8)]
        )

        # Plotear heatmap
        ax.imshow(zi.reshape(xi.shape).T, origin='lower',
                  extent=[0, 9, 0, court_l],
                  aspect='equal', cmap=cmap, zorder=1.5, interpolation='gaussian')
        
    except Exception as e:
        print(f"Error generando KDE para {player_id}: {e}")

    # Guardar
    output_path = f"heatmap_{player_id}.png"
    plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='#0A0A0F')
    plt.close(fig)
    return output_path



HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CLARA Match Report — {match_title}</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@900&display=swap');
        
        :root {{
            --bg: #0A0A0F;
            --bg-card: #14141A;
            --bone: #F0EDE3;
            --bone-dim: #A8A6A0;
            --accent: {accent_color};
            --line: #2A2A2F;
            --data-font: "SF Mono", "Monaco", "Inconsolata", monospace;
            --header-font: 'Barlow Condensed', sans-serif;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background-color: var(--bg);
            color: var(--bone);
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            line-height: 1.6;
            padding: 40px 20px;
        }}
        .container {{
            max-width: 1000px;
            margin: 0 auto;
        }}
        header {{
            border-bottom: 2px solid var(--accent);
            padding-bottom: 20px;
            margin-bottom: 40px;
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
        }}
        .header-main h1 {{
            font-family: var(--header-font);
            font-size: 48px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--bone);
            line-height: 0.9;
        }}
        .header-main .mode-badge {{
            display: inline-block;
            background: var(--accent);
            color: {logo_color};
            font-family: var(--header-font);
            font-size: 14px;
            padding: 2px 10px;
            border-radius: 0;
            vertical-align: middle;
            margin-left: 15px;
            letter-spacing: 1px;
        }}
        .header-meta {{
            text-align: right;
            font-family: var(--data-font);
            font-size: 12px;
            color: var(--bone-dim);
        }}
        
        .section-title {{
            font-family: var(--header-font);
            font-size: 24px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--accent);
            margin: 40px 0 20px;
            border-bottom: 1px solid var(--line);
            padding-bottom: 5px;
        }}

        /* Grid Layouts */
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .card {{
            background: var(--bg-card);
            border: 1px solid var(--line);
            padding: 20px;
            position: relative;
        }}
        .card .label {{
            font-family: var(--header-font);
            font-size: 14px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--bone-dim);
            margin-bottom: 5px;
        }}
        .card .value {{
            font-family: var(--header-font);
            font-size: 42px;
            color: var(--bone);
            line-height: 1;
        }}
        .card .sub {{
            font-family: var(--data-font);
            font-size: 11px;
            color: var(--accent);
            margin-top: 5px;
        }}

        /* Visualizations */
        .chart-container {{
            background: var(--bg-card);
            border: 1px solid var(--line);
            margin-bottom: 20px;
            padding: 10px;
        }}
        .heatmap-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .heatmap-card {{
            text-align: center;
            background: var(--bg-card);
            padding: 15px;
            border: 1px solid var(--line);
        }}
        .heatmap-card img {{
            max-width: 100%;
            height: auto;
            border: 1px solid var(--line);
        }}
        .heatmap-card .player-id {{
            font-family: var(--header-font);
            margin-top: 10px;
            color: var(--accent);
            font-size: 18px;
        }}

        /* Tables */
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 30px;
            font-family: var(--data-font);
            font-size: 13px;
        }}
        th {{
            text-align: left;
            color: var(--bone-dim);
            font-weight: normal;
            text-transform: uppercase;
            font-size: 11px;
            padding: 10px;
            border-bottom: 1px solid var(--line);
        }}
        td {{
            padding: 12px 10px;
            border-bottom: 1px solid var(--line);
        }}
        tr:hover {{ background: #1A1A25; }}
        .text-right {{ text-align: right; }}
        .highlight {{ color: var(--accent); font-weight: bold; }}

        /* Scouting Comparison */
        .comparison-container {{
            display: flex;
            gap: 40px;
            margin-bottom: 40px;
        }}
        .team-column {{
            flex: 1;
        }}
        .team-header {{
            background: var(--accent);
            color: {logo_color};
            font-family: var(--header-font);
            padding: 15px;
            text-align: center;
            font-weight: bold;
            font-size: 20px;
            text-transform: uppercase;
            letter-spacing: 2px;
            margin-bottom: 20px;
        }}

        /* Observations */
        .observations {{
            background: var(--bg-card);
            border-left: 4px solid var(--accent);
            padding: 20px;
            margin-top: 30px;
            font-style: italic;
            color: var(--bone);
        }}
        .tag-list {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 15px;
        }}
        .tag {{
            background: #1A1A25;
            color: var(--bone);
            font-family: var(--data-font);
            font-size: 11px;
            padding: 4px 10px;
            border: 1px solid var(--line);
        }}

        /* Print optimization */
        @media print {{
            body {{ background: white; color: black; padding: 0; }}
            .container {{ max-width: 100%; }}
            .card {{ border: 1px solid #ccc; background: white; }}
            .card .value, td, .header-meta {{ color: black; }}
            .section-title {{ border-bottom: 2px solid black; color: black; }}
            .accent-bg {{ background: #888 !important; color: white !important; }}
            .bg-card {{ background: white !important; }}
            .observations {{ border: 1px solid #ccc; background: #f9f9f9 !important; color: black; }}
            .tag {{ border: 1px solid #ccc; background: white; color: black; }}
            .chart-container, .heatmap-card {{ border: 1px solid #ccc; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div class="header-main">
                <div class="brand" style="font-family: var(--header-font); font-size: 14px; letter-spacing: 2px; color: var(--bone-dim); margin-bottom: 5px;">CLARA v2.0 // INDUSTRIAL ENGINE</div>
                <h1>{match_title}<span class="mode-badge">{mode_label}</span></h1>
            </div>
            <div class="header-meta">
                <div>VIDEO: {video_name}</div>
                <div>GENERADO: {timestamp}</div>
            </div>
        </header>

        {content}

        <footer>
            <div style="margin-top: 80px; font-family: var(--header-font); font-size: 14px; color: var(--bone-dim); text-align: center; letter-spacing: 1px; text-transform: uppercase;">
                CLARA v2.0 // PROYECTO AURORA — Pequeñas. Totales.
            </div>
        </footer>
    </div>
</body>
</html>
"""

def generate_normal_mode(data, reason_data=None, categoria_hex="#C9A84C", heatmap_images=None):
    """Contenido para modo NORMAL (Las Chispas)"""
    tracks = data.get("tracks", [])
    play_summary = data.get("play_summary", {})
    touches = data.get("touches", [])
    
    # Resumen superior
    summary_html = f'''
    <div class="summary-grid">
        <div class="card">
            <div class="label">Rallies Totales</div>
            <div class="value">{play_summary.get("n_rallies", 0)}</div>
        </div>
        <div class="card">
            <div class="label">Duración Play</div>
            <div class="value">{play_summary.get("total_play_s", 0):.1f}s</div>
        </div>
        <div class="card">
            <div class="label">Calidad CV</div>
            <div class="value">{data.get("quality_score", 0)}%</div>
            <div class="sub">{data.get("quality_breakdown", {}).get("tracks", "")}</div>
        </div>
    </div>
    '''

    # Plotly Visuals
    bars_html = f'''
    <h2 class="section-title">Comparativa de Rendimiento</h2>
    <div class="chart-container">
        {generate_player_bars(tracks, categoria_hex)}
    </div>
    '''
    
    timeline_html = f'''
    <h2 class="section-title">Análisis de Rallies</h2>
    <div class="chart-container">
        {generate_rally_timeline(touches, tracks, categoria_hex)}
    </div>
    '''

    # Heatmaps base64
    heatmaps_html = ""
    if heatmap_images:
        heatmap_cards = []
        for pid, img_path in heatmap_images.items():
            b64 = img_to_base64(img_path)
            if b64:
                dorsal = next((_identity_label(t) for t in tracks if str(t.get("id")) == pid), f"#{pid}")
                heatmap_cards.append(f'''
                <div class="heatmap-card">
                    <img src="{b64}" alt="Heatmap {dorsal}">
                    <div class="player-id">{dorsal}</div>
                </div>
                ''')
        
        if heatmap_cards:
            heatmaps_html = f'''
            <h2 class="section-title">Posicionamiento Espacial (Heatmaps)</h2>
            <div class="heatmap-grid">
                {"".join(heatmap_cards)}
            </div>
            '''

    # Tabla de jugadoras: consolida por `player_id` confirmado y mantiene los tracks
    # provisionales/rivales aparte sin perder sus toques candidatos.
    touches_by_pid = {}
    touches_by_tid = {}
    for t in touches:
        pid = t.get("player_id")
        tid = t.get("track_id") if t.get("track_id") is not None else t.get("candidate_track_id")
        if pid is not None:
            touches_by_pid[pid] = touches_by_pid.get(pid, 0) + 1
        elif tid is not None:
            touches_by_tid[tid] = touches_by_tid.get(tid, 0) + 1

    consolidated = []
    by_pid_rows = {}
    for t in tracks:
        pid = t.get("player_id")
        if pid is not None and t.get("player_status") == "confirmed":
            if pid not in by_pid_rows:
                by_pid_rows[pid] = dict(t)
                consolidated.append(by_pid_rows[pid])
            else:
                prev = by_pid_rows[pid]
                prev["distance_m"] = round(float(prev.get("distance_m") or 0) + float(t.get("distance_m") or 0), 1)
                prev["seconds_tracked"] = round(float(prev.get("seconds_tracked") or 0) + float(t.get("seconds_tracked") or 0), 1)
                if t.get("is_libero"):
                    prev["is_libero"] = True
        else:
            consolidated.append(t)

    rows = []
    for t in consolidated:
        tid = t.get("id")
        pid = t.get("player_id")
        dorsal = _identity_label(t)
        if t.get("is_libero"):
            dorsal = f"{dorsal} (L)"
        dist = float(t.get("distance_m") or 0)
        speed = float(t.get("avg_speed_m_per_s") or 0)
        zone = t.get("dominant_zone", "N/A")
        n_touches = (
            touches_by_pid.get(pid, 0)
            if (pid is not None and t.get("player_status") == "confirmed")
            else touches_by_tid.get(tid, 0)
        )

        ji = _real_jump_metric(t)
        jump_idx = f"{ji:.2f}" if ji is not None else "N/D"
        
        rows.append(f"""
        <tr>
            <td><span class="highlight">{dorsal}</span></td>
            <td class="text-right">{dist:.1f}m</td>
            <td class="text-right">{speed:.2f}m/s</td>
            <td class="text-right">{n_touches}</td>
            <td class="text-right">{jump_idx}</td>
            <td class="text-right">{zone}</td>
            <td class="text-right">{t.get("reliability", "---")}</td>
        </tr>
        """)
    
    table_html = f'''
    <h2 class="section-title">Métricas Individuales</h2>
    <table>
        <thead>
            <tr>
                <th>Jugadora</th>
                <th class="text-right">Distancia</th>
                <th class="text-right">Vel. Media</th>
                <th class="text-right">Toques</th>
                <th class="text-right">Jump Index</th>
                <th class="text-right">Zona Dom.</th>
                <th class="text-right">Confianza</th>
            </tr>
        </thead>
        <tbody>
            {"".join(rows)}
        </tbody>
    </table>
    '''

    # Acciones FIVB (nunca reclasificar toques sin etiqueta como "Freeball")
    actions_html = ""
    if touches:
        counts = {}
        for t in touches:
            label = t.get("label") or "unclassified"
            es_label = FIVB_ES.get(label, label)
            counts[es_label] = counts.get(es_label, 0) + 1
        
        action_cards = "".join([f'''
            <div class="card">
                <div class="label">{label}</div>
                <div class="value">{count}</div>
            </div>
        ''' for label, count in counts.items()])
        
        actions_html = f'''
            <h2 class="section-title">Distribución de Acciones (FIVB)</h2>
            <div class="summary-grid">
                {action_cards}
            </div>
        '''
        # Resumen táctico Data Volley (recepción #/+/!/-///=, colocadoras y rotaciones)
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
            from tactical_analytics import compute_tactical_summary
            tact = compute_tactical_summary(data)
            rec_cards = []
            for team, st in (tact.get("reception_quality") or {}).get("by_team", {}).items():
                rec_cards.append(f'''
                <div class="card">
                    <div class="label">Recepción Equipo {team} (0–3)</div>
                    <div class="value">{st["avg_rating_0_3"]:.2f}</div>
                    <div class="sub">{st["perfect_pct"]*100:.0f}% # · {st["positive_pct"]*100:.0f}% #+</div>
                </div>
                ''')
            for team, info in (tact.get("setters") or {}).items():
                rec_cards.append(f'''
                <div class="card">
                    <div class="label">Colocadora Equipo {team}</div>
                    <div class="value">{info["actor_id"]}</div>
                    <div class="sub">{info["set_count"]}/{info["team_total_sets"]} colocadas</div>
                </div>
                ''')
            if rec_cards:
                actions_html += f'''
                <h2 class="section-title">Inteligencia Táctica (Data Volley)</h2>
                <div class="summary-grid">
                    {"".join(rec_cards)}
                </div>
                '''
        except Exception:
            pass

    # Observaciones
    obs_html = ""
    if reason_data:
        # clara_reason anida TODO el razonamiento bajo ["scouting"] — leer ahí
        # (antes se leía a nivel raíz y el reporte salía siempre "Sin datos").
        rb = (reason_data.get("scouting", reason_data)
              if isinstance(reason_data, dict) else {})
        balon = rb.get("balon") if isinstance(rb.get("balon"), dict) else {}
        obs_html = f'''
        <h2 class="section-title">Observaciones Tácticas</h2>
        <div class="observations">
            <p><strong>Resumen:</strong> {rb.get("resumen_general", "Sin datos.")}</p>
            <p style="margin-top:10px;"><strong>Tendencias de balón:</strong> {balon.get("tendencias", "N/A")}</p>
        </div>
        '''
    else:
        tags = []
        if play_summary.get("avg_rally_s", 0) > 10: tags.append("Rallies Largos")
        if data.get("ball_detection_rate", 0) > 0.7: tags.append("Alta Visibilidad Balón")
        tag_html = "".join([f'<span class="tag">{tag}</span>' for tag in tags])
        obs_html = f'''
        <h2 class="section-title">Flags del Set</h2>
        <div class="tag-list">{tag_html}</div>
        '''

    return summary_html + bars_html + timeline_html + heatmaps_html + table_html + actions_html + obs_html

def generate_scouting_mode(data, team_a_name="TEAM A", team_b_name="TEAM B"):
    """Reporte comparativo de SCOUTING (consume scouting_rival.json de
    lucia_pipeline._build_scouting_report). Defensivo ante campos faltantes —
    antes esta función no existía y --mode scouting reventaba con NameError.
    """
    warn = data.get("_warning")
    ta = data.get("team_a", {}) or {}
    tb = data.get("team_b", {}) or {}
    flags = data.get("tactical_flags", {}) or {}
    ta_players = ta.get("metrics_per_player", {}) or {}
    tb_players = tb.get("metrics_per_player", {}) or {}

    warn_html = (f'<div class="observations"><p><strong>⚠ Aviso:</strong> '
                 f'{warn}</p></div>' if warn else "")

    def _fmt(v, nd=2):
        return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "—"

    def team_card(name, players):
        rows = "".join(
            f"<tr><td>#{tid}</td><td>{m.get('dominant_zone') or '—'}</td>"
            f"<td>{_fmt(m.get('avg_speed_m_per_s'))}</td>"
            f"<td>{_fmt(m.get('distance_m'), 1)}</td>"
            f"<td>{m.get('reliability') or '—'}</td></tr>"
            for tid, m in sorted(players.items())
        ) or '<tr><td colspan="5">Sin jugadoras detectadas</td></tr>'
        return f'''
        <div class="card" style="flex:1; min-width:280px;">
            <div class="label">{name} · {len(players)} jugadoras</div>
            <table style="width:100%; border-collapse:collapse; margin-top:8px;
                          font-size:13px; color:var(--bone, #F0EDE3);">
              <thead><tr style="text-align:left; opacity:0.6;">
                <th>ID</th><th>Zona dom.</th><th>Vel m/s</th><th>Dist m</th>
                <th>Fiab.</th></tr></thead>
              <tbody>{rows}</tbody>
            </table>
        </div>'''

    flags_items = "".join(
        f'<div class="card"><div class="label">{k}</div>'
        f'<div class="sub">{v}</div></div>'
        for k, v in flags.items()
    ) or '<div class="card"><div class="sub">Sin flags tácticos.</div></div>'

    return f'''
    {warn_html}
    <h2 class="section-title">Comparativa de Equipos</h2>
    <div class="summary-grid" style="display:flex; gap:16px; flex-wrap:wrap;">
        {team_card(team_a_name, ta_players)}
        {team_card(team_b_name, tb_players)}
    </div>
    <h2 class="section-title">Flags Tácticos</h2>
    <div class="summary-grid">{flags_items}</div>
    '''


def main():
    parser = argparse.ArgumentParser(description="Generador de reportes CLARA")
    parser.add_argument("input", help="JSON de entrada (scouting_data.json o scouting_rival.json)")
    parser.add_argument("--mode", choices=["normal", "scouting"], default="normal", help="Modo del reporte")
    parser.add_argument("--team-a", default="TEAM A", help="Nombre equipo A (izquierda)")
    parser.add_argument("--team-b", default="TEAM B", help="Nombre equipo B (derecha)")
    parser.add_argument("--categoria", choices=list(CATEGORIAS.keys()), default=None, help="Categoría de Las Chispas")
    parser.add_argument("--output", help="Ruta de salida del HTML")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: No se encuentra {args.input}")
        sys.exit(1)

    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)

    # Preferir el JSON ENRIQUECIDO si existe junto al base (trae 'touches').
    active_path = input_path
    enriched = input_path.with_name(
        input_path.stem + "_enriched" + input_path.suffix)
    if enriched.exists() and not input_path.stem.endswith("_enriched"):
        try:
            with open(enriched, encoding="utf-8") as f:
                data = json.load(f)
            active_path = enriched
            print(f"[report] usando JSON enriquecido (con toques): {enriched.name}")
        except Exception as exc:
            print(f"⚠ [report] no se pudo leer {enriched.name}: {exc}")

    # Geometría de cancha para los dibujos (media vs completa). Antes draw_court/
    # heatmap hardcodeaban 18 m y los datos de minivoleibol (y∈[0,9]) colapsaban
    # en el tercio inferior.
    _cs = data.get("court_size_m") or [9, 18]
    court_l = float(_cs[1]) if len(_cs) > 1 else 18.0
    net_y = data.get("net_y")
    half_court = bool(data.get("half_court", False))

    # Identidad Visual Dinámica
    accent_color = "#C9A84C"  # Oro viejo fallback
    logo_color = "#0A0A0F"
    
    if args.categoria and args.categoria in CATEGORIAS:
        cat = CATEGORIAS[args.categoria]
        accent_color = cat["hex"]
        logo_color = cat["logo"]
        if args.mode == "normal":
            nombre_display = cat.get("externo") or args.categoria.capitalize()
            args.team_a = nombre_display

    # Heatmaps (solo modo normal)
    heatmap_images = {}
    if args.mode == "normal":
        tracks = data.get("tracks", [])
        # track_samples es array TOP-LEVEL en scouting_data.json:
        #   [{"id": tid, "samples": [{"court_x":..., "court_y":...}, ...]}, ...]
        # NO está anidado dentro de cada track individual.
        track_samples_list = data.get("track_samples", [])
        samples_by_track: dict = {}
        for ts in track_samples_list:
            tid = ts.get("id")
            if tid is not None:
                samples_by_track[tid] = ts.get("samples", [])

        for t in tracks:
            tid = t.get("id")
            if tid is None:
                continue
            player_samples = samples_by_track.get(tid, [])
            # Mínimo 3 posiciones con court_x/court_y registradas
            valid = [s for s in player_samples
                     if s.get("court_x") is not None and s.get("court_y") is not None]
            if len(valid) >= 3:
                img_path = generate_heatmap(valid, accent_color, str(tid),
                                            court_l=court_l, net_y=net_y,
                                            half_court=half_court)
                if img_path:
                    heatmap_images[str(tid)] = img_path

    # Buscar el JSON de razonamiento táctico producido por clara_reason.py
    # (emite <stem>_reason.json, ej. scouting_data_enriched_reason.json o scouting_data_reason.json)
    reason_data = None
    reason_candidates = [
        active_path.with_name(active_path.stem + "_reason.json"),
        input_path.with_name(input_path.stem + "_reason.json"),
        input_path.parent / "scouting_data_enriched_reason.json",
        input_path.parent / "scouting_data_reason.json",
        input_path.parent / "scouting_reason.json",
    ]
    for reason_path in reason_candidates:
        if reason_path.exists():
            try:
                with open(reason_path, encoding="utf-8") as f:
                    reason_data = json.load(f)
                print(f"[report] razonamiento táctico cargado: {reason_path.name}")
                break
            except Exception as exc:
                print(f"⚠ [report] error leyendo {reason_path.name}: {exc}")

    # Metadata
    video_name = data.get("video", input_path.name)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    
    if args.mode == "normal":
        match_title = f"REPORTE DE PARTIDO: {args.team_a}"
        content = generate_normal_mode(data, reason_data, accent_color, heatmap_images)
        mode_label = "NORMAL / LAS CHISPAS"
    else:
        match_title = f"SCOUTING: {args.team_a} vs {args.team_b}"
        content = generate_scouting_mode(data, args.team_a, args.team_b)
        mode_label = "SCOUTING RIVAL"

    # Generar HTML final
    html = HTML_TEMPLATE.format(
        match_title=match_title,
        mode_label=mode_label,
        video_name=video_name,
        timestamp=timestamp,
        content=content,
        accent_color=accent_color,
        logo_color=logo_color
    )

    if not args.output:
        date_str = datetime.now().strftime("%Y%m%d")
        output_name = f"{date_str}_{args.mode}_report.html"
        output_path = input_path.parent / output_name
    else:
        output_path = Path(args.output)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    # Cleanup heatmaps
    for img_path in heatmap_images.values():
        try: Path(img_path).unlink()
        except: pass

    print(f"✓ Reporte generado: {output_path}")


if __name__ == "__main__":
    main()
