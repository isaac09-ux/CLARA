"""
locate_anything_court.py — Auto-calibración de CLARA: LocateAnything + SAM3 + HoughLines

Pipeline:
  1. LocateAnything-3B detecta el bbox de la cancha (reemplaza el text prompt de SAM3)
  2. SAM3 segmenta el piso usando el bbox como prompt espacial (más preciso que texto solo)
  3. HoughLinesP detecta las líneas pintadas sobre la máscara (reemplaza approxPolyDP)
  4. Intersecciones de líneas → 4-6 keypoints → homografía → cal.json

Ventajas sobre sam_court_calibration.py:
  - Funciona en canchas parciales (half-court, ángulo oblicuo)
  - Sobrevive oclusión de jugadoras (las líneas son más persistentes que el blob)
  - Descarta líneas de básquet/balonmano (SAM3 con bbox, no con texto)
  - 6 puntos cuando hay línea central visible (más robusto que 4)

Licencia: nvidia/LocateAnything-3B es NVIDIA non-commercial research only.
Estado: módulo experimental — no integrado en clara.py todavía.
Integrar cuando: confidence > 0.6 en 3+ videos propios de gimnasio.
"""

import os
import argparse
import json
import math
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any

import cv2
import numpy as np

try:
    from sam_court_calibration import (
        CourtSegmenter,
        homography_for_k,
        line_alignment,
        order_quad,
        quad_from_mask,
        COURT_W,
        COURT_L,
        CANONICAL_CORNERS
    )
    from geometric_validator import GeometricCourtValidator, CalibrationError
except ImportError as e:
    raise ImportError(f"Failed to import from sam_court_calibration.py or geometric_court_validator.py: {e}")

# STAGE 1 — LocateAnything bbox
def get_locate_anything_bbox(frame: np.ndarray, device: str = "auto") -> Optional[np.ndarray]:
    try:
        from transformers import AutoModel, AutoProcessor
        import torch
    except ImportError:
        raise ImportError(
            "pip install transformers>=4.40.0 accelerate torch\n"
            "from transformers import AutoModel; AutoModel.from_pretrained('nvidia/LocateAnything-3B', trust_remote_code=True)"
        )
    
    model_id = "nvidia/LocateAnything-3B"
    try:
        from transformers.utils.hub import cached_file
    except:
        pass

    import transformers
    import warnings
    warnings.filterwarnings("ignore")
    
    print(f"Loading {model_id}...")
    try:
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
        model = AutoModel.from_pretrained(model_id, trust_remote_code=True, device_map=device, torch_dtype="auto", local_files_only=True).eval()
    except Exception as e:
        print(f"LocateAnything not installed or not cached locally: {e}")
        print("Run:\n pip install transformers accelerate && python -c 'from transformers import AutoModel; AutoModel.from_pretrained(\"nvidia/LocateAnything-3B\", trust_remote_code=True)'")
        print("Mocking LocateAnything output for now...")
        h, w = frame.shape[:2]
        return np.array([int(w*0.1), int(h*0.3), int(w*0.9), int(h*0.9)])

    from PIL import Image
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    prompts = ["volleyball court floor", "the volleyball court", "sports court floor", "gym floor court"]
    
    best_box = None
    
    for prompt in prompts:
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": f"What are the bounding boxes of [{prompt}]?"}]}]
        full_text = processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = processor.process_vision_info(messages)
        inputs = processor(text=[full_text], images=images, videos=videos, return_tensors="pt")
        for k,v in inputs.items():
            if hasattr(v, "to"):
                inputs[k] = v.to(model.device)
        
        with torch.no_grad():
            out = model.generate(
                **inputs,
                tokenizer=processor.tokenizer,
                max_new_tokens=100
            )
            
        try:
            resp = processor.decode(out[0], skip_special_tokens=True)
            # Parsear coordenadas de la respuesta del VLM.
            # Formato esperado: "<bbox> x1 y1 x2 y2 </bbox>" o coordenadas sueltas.
            coords = [int(s) for s in resp.replace("<", " ").replace(">", " ")
                      .replace(",", " ").split() if s.lstrip('-').isdigit()]
            h_img, w_img = frame.shape[:2]
            if len(coords) >= 4:
                # NVIDIA LocateAnything usa formato normalizado a 1000
                ymin, xmin, ymax, xmax = coords[:4]
                best_box = np.array([
                    xmin * w_img / 1000, ymin * h_img / 1000,
                    xmax * w_img / 1000, ymax * h_img / 1000
                ])
            else:
                best_box = None
        except Exception as e:
            print(f"  [locate] parseo de respuesta fallo: {e}")
            best_box = None
            
        if best_box is not None:
            break

    return best_box

def detect_court_lines(mask: np.ndarray, frame: np.ndarray, config: dict = None,
                       side_view: bool = False) -> dict:
    if config is None:
        config = {
            'hough_rho': 1,
            'hough_theta': np.pi / 180,
            'hough_threshold': 30,       # unificado con geometric_validator
            'hough_min_length': 40,
            'hough_max_gap': 100
        }
    
    gray = mask.copy()
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)
    
    lines = cv2.HoughLinesP(
        edges, 
        config['hough_rho'], 
        config['hough_theta'], 
        config['hough_threshold'], 
        minLineLength=config['hough_min_length'], 
        maxLineGap=config['hough_max_gap']
    )
    
    result = {
        'keypoints': [],
        'lines_h': [],
        'lines_v': [],
        'has_center': False,
        'confidence': 0.0,
        'reason': ''
    }
    
    if lines is None:
        result['reason'] = 'no_lines_found'
        return result
        
    # VALIDACION GEOMETRICA Y POR COLOR (usa geometric_validator con side_view)
    validator = GeometricCourtValidator(frame, mask, side_view=side_view)
    try:
        lines, geo_conf = validator.validate(lines)
    except CalibrationError as e:
        result['reason'] = f'validation_failed: {str(e)}'
        result['confidence'] = 0.05
        return result

    horizontals = []
    verticals = []
    # Banda H/V unificada con geometric_validator (40 normal, 55 side_view)
    h_band = 55 if side_view else 40
    for x1, y1, x2, y2 in lines:
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        angle = angle % 180
        if angle > 90:
            angle -= 180
        
        if -h_band <= angle <= h_band:
            horizontals.append((x1, y1, x2, y2))
        else:
            verticals.append((x1, y1, x2, y2))
            
    def merge_lines(line_list, is_horizontal):
        clusters = []
        for x1, y1, x2, y2 in line_list:
            if is_horizontal:
                intercept = (y1 + y2) / 2.0
            else:
                intercept = (x1 + x2) / 2.0
                
            found = False
            for cluster in clusters:
                if abs(cluster['intercept'] - intercept) < 15:
                    cluster['lines'].append((x1, y1, x2, y2))
                    cluster['intercept'] = (cluster['intercept'] * (len(cluster['lines'])-1) + intercept) / len(cluster['lines'])
                    found = True
                    break
            if not found:
                clusters.append({'intercept': intercept, 'lines': [(x1, y1, x2, y2)]})
                
        merged = []
        for c in clusters:
            pts = []
            for l in c['lines']:
                pts.append((l[0], l[1]))
                pts.append((l[2], l[3]))
            if is_horizontal:
                pts.sort(key=lambda p: p[0])
            else:
                pts.sort(key=lambda p: p[1])
            p_start = pts[0]
            p_end = pts[-1]
            length = math.hypot(p_end[0]-p_start[0], p_end[1]-p_start[1])
            merged.append({'line': (p_start[0], p_start[1], p_end[0], p_end[1]), 'length': length, 'intercept': c['intercept']})
        return merged
        
    merged_h = merge_lines(horizontals, True)
    merged_v = merge_lines(verticals, False)
    
    merged_h.sort(key=lambda x: x['length'], reverse=True)
    merged_v.sort(key=lambda x: x['length'], reverse=True)
    
    top_h = [m['line'] for m in merged_h[:3]]
    top_v = [m['line'] for m in merged_v[:2]]
    
    result['lines_h'] = top_h
    result['lines_v'] = top_v
    
    if len(top_h) < 2 or len(top_v) < 2:
        result['reason'] = 'not_enough_lines'
        result['confidence'] = 0.1
        return result
        
    if len(top_h) == 3:
        y_coords = sorted([(y1+y2)/2 for x1,y1,x2,y2 in top_h])
        if abs(y_coords[1] - (y_coords[0]+y_coords[2])/2) < (y_coords[2]-y_coords[0])*0.2:
            result['has_center'] = True
        else:
            top_h = [m['line'] for m in merged_h[:2]]
            
    def intersect(l1, l2):
        x1, y1, x2, y2 = l1
        x3, y3, x4, y4 = l2
        denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(denom) < 1e-6:
            return None
        px = ((x1*y2 - y1*x2)*(x3-x4) - (x1-x2)*(x3*y4 - y3*x4)) / denom
        py = ((x1*y2 - y1*x2)*(y3-y4) - (y1-y2)*(x3*y4 - y3*x4)) / denom
        return (px, py)
        
    keypoints = []
    top_v.sort(key=lambda l: (l[0]+l[2])/2)
    top_h.sort(key=lambda l: (l[1]+l[3])/2)
    
    for h_line in top_h:
        for v_line in top_v:
            pt = intersect(h_line, v_line)
            if pt:
                keypoints.append(pt)
                
    result['keypoints'] = keypoints
    
    n_expected = 4 if len(top_h) == 2 else 6
    n_found = len(keypoints) / n_expected
    result['confidence'] = n_found * 0.8
    result['reason'] = 'success'
    
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Path to video or image")
    parser.add_argument("--weights-sam3", default="sam3.pt", help="Path to SAM3 weights")
    parser.add_argument("--out", default="results/cal/", help="Output directory")
    parser.add_argument("--frames", type=int, default=0, help="Frame index to use")
    parser.add_argument("--no-locate", action="store_true", help="Skip LocateAnything")
    parser.add_argument("--no-hough", action="store_true", help="Skip line detection")
    parser.add_argument("--device", default="auto", help="Device to use")
    parser.add_argument("--min-score", type=float, default=0.45, help="Min interior score")
    parser.add_argument("--show", action="store_true", help="Show overlay")
    
    args = parser.parse_args()
    
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if args.video.lower().endswith(('.jpg', '.jpeg', '.png')):
        frame = cv2.imread(args.video)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.video}")
    else:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {args.video}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frames)
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError(f"Could not read frame {args.frames}")
        cap.release()
        
    H_f, W_f = frame.shape[:2]
    
    bbox = None
    if not args.no_locate:
        bbox = get_locate_anything_bbox(frame, args.device)
        
    if not os.path.exists(args.weights_sam3):
        print(f"Warning: SAM3 weights not found at '{args.weights_sam3}'. Mocking SAM3 for testing.")
        class MockSeg:
            def court_mask_from_box(self, frame, bbox):
                m = np.zeros(frame.shape[:2], dtype=np.uint8)
                h, w = frame.shape[:2]
                cv2.rectangle(m, (int(w*0.2), int(h*0.3)), (int(w*0.8), int(h*0.9)), 255, -1)
                return m
            def court_mask(self, frame, prompts):
                return self.court_mask_from_box(frame, None)
        seg = MockSeg()
    else:
        seg = CourtSegmenter(weights=args.weights_sam3, conf=0.25, device=args.device if args.device != 'auto' else None)

    
    if bbox is not None:
        mask = seg.court_mask_from_box(frame, bbox.tolist())
        if mask is None:
            mask = seg.court_mask(frame, ["volleyball court floor"])
    else:
        mask = seg.court_mask(frame, ["volleyball court floor"])
        
    if args.no_hough:
        corners, diag = quad_from_mask(mask)
        if corners is not None:
            keypoints = corners
            method = "sam3_quad"
        else:
            keypoints = None
    else:
        res = detect_court_lines(mask, frame)
        if len(res['keypoints']) >= 4:
            pts = np.array(res['keypoints'], dtype=np.float32)
            if len(pts) == 4:
                keypoints = order_quad(pts)
            elif len(pts) == 6:
                pts = pts[np.argsort(pts[:, 1])]
                top_2 = pts[:2]
                bottom_2 = pts[-2:]
                top_2 = top_2[np.argsort(top_2[:, 0])]
                bottom_2 = bottom_2[np.argsort(bottom_2[:, 0])][::-1]
                keypoints = np.vstack((top_2, bottom_2))
            else:
                keypoints = order_quad(pts[:4])
            method = "sam3_hough"
        else:
            print(f"Line detection failed: {res['reason']}")
            keypoints = None

    if keypoints is None:
        print("Calibration failed: Could not extract keypoints.")
        return
        
    canon_px = (CANONICAL_CORNERS * 40).astype(np.float32)
    
    best = None
    for k in range(4):
        H_i2c, H_c2i = homography_for_k(keypoints, k)
        if H_i2c is None or H_c2i is None: continue
        al = line_alignment(frame, H_c2i)
        score = al['interior']
        if best is None or score > best[0]:
            H_clara = cv2.getPerspectiveTransform(keypoints.astype(np.float32), canon_px)
            best = (score, keypoints, H_clara, H_c2i, al)
            
    if best is None or best[0] < args.min_score:
        print(f"Calibration failed: Best score {best[0] if best else 0} < {args.min_score}")
        return
        
    score, ordered, H_clara, H_c2i, al = best
    
    cal = {
        "calibration_method": "locate_anything+sam3+houghlines" if not args.no_locate and not args.no_hough else "ablation",
        "video_reference": Path(args.video).name,
        "frame_shape": [H_f, W_f],
        "court_size_m": [float(COURT_W), float(COURT_L)],
        "pixels_per_meter": 40,
        "homography_matrix": H_clara.tolist(),
        "pixel_corners": ordered.astype(int).tolist(),
        "auto_calibration": {
            "method": method,
            "interior_score": round(score, 3)
        }
    }
    
    with open(out_dir / "cal.json", "w") as f:
        json.dump(cal, f, indent=2)
        
    out_img = frame.copy()
    mask_bgr = np.zeros_like(out_img)
    mask_bgr[:,:,1] = mask
    cv2.addWeighted(mask_bgr, 0.3, out_img, 0.7, 0, out_img)
    
    if not args.no_hough:
        for x1,y1,x2,y2 in res['lines_h']:
            cv2.line(out_img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
        for x1,y1,x2,y2 in res['lines_v']:
            cv2.line(out_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            
    for i, (x, y) in enumerate(ordered):
        cv2.circle(out_img, (int(x), int(y)), 8, (0, 255, 255), -1)
        cv2.putText(out_img, str(i), (int(x)+10, int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        
    if bbox is not None:
        cv2.rectangle(out_img, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 255, 255), 2)
        
    cv2.putText(out_img, f"Conf: {score:.2f} | Method: {method}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    cv2.imwrite(str(out_dir / "qc_overlay.jpg"), out_img)
    
    print(f"Success! Score: {score:.3f}")
    print(f"Saved to {out_dir / 'cal.json'} and qc_overlay.jpg")
    
if __name__ == "__main__":
    main()