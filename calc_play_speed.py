import json
import sys
import numpy as np
from pathlib import Path

def calculate_play_speed(path):
    with open(path) as f:
        data = json.load(f)
    
    fps = data.get('fps')
    if not fps:
        ball = data.get('ball_trajectory', [])
        fps = ball[-1][0] / data.get('duration_s', 1) if ball else 30.0

    rallies = data.get('rallies', [])
    if not rallies:
        # Fallback to touch_rallies if exist
        rallies = data.get('touch_rallies', [])

    def is_in_rally(frame):
        for r in rallies:
            if r['start_frame'] <= frame <= r['end_frame']:
                return True
        return False

    results = []
    track_samples = data.get('track_samples', [])
    if not track_samples:
        # Some JSONs store it inside tracks[i]['samples'] if it's a list
        for t in data.get('tracks', []):
            if isinstance(t.get('samples'), list):
                track_samples.append({'id': t['id'], 'samples': t['samples']})

    for ts in track_samples:
        tid = ts['id']
        samples = ts['samples']
        
        # Filter samples that are within a rally
        rally_samples = [s for s in samples if is_in_rally(s['frame'])]
        
        if len(rally_samples) < 10:
            continue
            
        xs = np.array([s['court_x'] for s in rally_samples])
        ys = np.array([s['court_y'] for s in rally_samples])
        
        # Distance only between consecutive samples in rally
        dist_m = 0
        for i in range(1, len(rally_samples)):
            # Only count if they are consecutive in terms of the stride
            if rally_samples[i]['frame'] - rally_samples[i-1]['frame'] <= 10: # Allow some gap
                dx = rally_samples[i]['court_x'] - rally_samples[i-1]['court_x']
                dy = rally_samples[i]['court_y'] - rally_samples[i-1]['court_y']
                dist_m += np.sqrt(dx*dx + dy*dy)
        
        # Time span in rally
        # Note: if the player participates in multiple rallies, we should sum their durations
        # but here we simplify to the time they were actually tracked within rallies
        t_span = (len(rally_samples) * data.get('stride', 1)) / fps
        
        play_speed = dist_m / t_span if t_span > 0 else 0
        results.append(play_speed)
    
    if results:
        return sum(results) / len(results)
    return 0

if __name__ == '__main__':
    path = sys.argv[1]
    avg_play_speed = calculate_play_speed(path)
    print(f"Average Play Speed (Rallies only): {avg_play_speed:.2f} m/s")
