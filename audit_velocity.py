import os
import json
from pathlib import Path

def audit_velocity():
    results = []
    for root, dirs, files in os.walk('out'):
        if 'scouting_data.json' in files:
            f_path = Path(root) / 'scouting_data.json'
            try:
                with open(f_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                tracks = data.get('tracks', [])
                if not tracks: continue
                
                avg_speeds = [t.get('avg_speed_m_per_s', 0) for t in tracks if t.get('avg_speed_m_per_s')]
                if not avg_speeds: continue
                
                mean_speed = sum(avg_speeds) / len(avg_speeds)
                
                results.append({
                    'path': str(f_path).replace(os.getcwd() + os.sep, ''),
                    'fps': data.get('fps', 'N/A'),
                    'stride': data.get('stride', 'N/A'),
                    'ppm': data.get('pixels_per_meter', 'N/A'),
                    'avg_speed': round(mean_speed, 2),
                    'video': data.get('video', 'unknown')
                })
            except:
                pass

    results.sort(key=lambda x: x['avg_speed'], reverse=True)

    headers = ["Path", "FPS", "Str", "PPM", "Avg Spd", "Video"]
    widths = [45, 5, 4, 5, 8, 25]
    
    header_row = " | ".join(f"{h:<{w}}" for h, w in zip(headers, widths))
    print(header_row)
    print("-+-".join("-" * w for w in widths))

    for r in results:
        row = [r['path'], str(r['fps']), str(r['stride']), str(r['ppm']), f"{r['avg_speed']} m/s", r['video']]
        print(" | ".join(f"{str(v):<{w}}" for v, w in zip(row, widths)))

if __name__ == '__main__':
    audit_velocity()
