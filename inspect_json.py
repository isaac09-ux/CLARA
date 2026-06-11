import json
import sys

def inspect_file(path):
    with open(path) as f:
        d = json.load(f)
    print(f"Video: {d.get('video')}")
    print(f"FPS: {d.get('fps')}")
    print(f"Stride: {d.get('stride')}")
    print(f"PPM: {d.get('pixels_per_meter')}")
    print(f"Duration (s): {d.get('duration_s')}")
    
    # Calculate inferred FPS if missing
    fps = d.get('fps')
    if not fps:
        # Looking at ball trajectory to find last frame
        ball = d.get('ball_trajectory', [])
        if ball:
            last_f = ball[-1][0]
            dur = d.get('duration_s', 1)
            fps = last_f / dur
            print(f"Inferred FPS: {fps:.2f}")

    if 'tracks' in d and len(d['tracks']) > 0:
        t0 = d['tracks'][0]
        # Find corresponding track_samples
        ts0 = next((ts for ts in d.get('track_samples', []) if ts['id'] == t0['id']), None)
        if ts0:
            f_start = ts0['samples'][0]['frame']
            f_end = ts0['samples'][-1]['frame']
            print(f"Track 0 Frame Span: {f_start} to {f_end} ({f_end - f_start} frames)")
            
            # Recalculate t_span with various FPS
            for test_fps in [30.0, 60.0]:
                calc_t = (f_end - f_start) / test_fps
                print(f"  t_span at {test_fps}fps: {calc_t:.2f}s")
        
        print(f"Track 0 ID: {t0.get('id')}")
        print(f"Track 0 Samples: {t0.get('samples')}")
        print(f"Track 0 Seconds: {t0.get('seconds_tracked')}")
        print(f"Track 0 Dist (m): {t0.get('distance_m')}")
        print(f"Track 0 Speed (m/s): {t0.get('avg_speed_m_per_s')}")
        
        # Recalculate speed manually
        s_dist = t0.get('distance_m', 0)
        s_time = t0.get('seconds_tracked', 1)
        calc_speed = s_dist / s_time if s_time > 0 else 0
        print(f"Manual Recalc Speed: {calc_speed:.2f} m/s")

if __name__ == '__main__':
    inspect_file(sys.argv[1])
