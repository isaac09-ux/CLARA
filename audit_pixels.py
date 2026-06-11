import json
import sys
import numpy as np

def audit_pixels(path):
    with open(path) as f:
        data = json.load(f)
    
    track_samples = data.get('track_samples', [])
    if not track_samples:
        return 0

    results = []
    for ts in track_samples[:5]: # Check first 5 tracks
        samples = ts['samples']
        # Note: some older JSONs might not have img_x/img_y in track_samples
        # if they were already projected to court.
        # Let's check a sample.
        if 'img_x' not in samples[0]:
            continue
            
        dist_px = 0
        for i in range(1, len(samples)):
            dx = samples[i]['img_x'] - samples[i-1]['img_x']
            dy = samples[i]['img_y'] - samples[i-1]['img_y']
            dist_px += np.sqrt(dx*dx + dy*dy)
        
        t_span = (samples[-1]['frame'] - samples[0]['frame'])
        if t_span > 0:
            results.append(dist_px / t_span)
    
    if results:
        return sum(results) / len(results)
    return 0

if __name__ == '__main__':
    p = sys.argv[1]
    avg_px_speed = audit_pixels(p)
    print(f"Average Pixel Speed: {avg_px_speed:.2f} px/frame")
