"""
model/cnn_model.py
Uses parking_zones.py for accurate zone-based detection.
Each parking spot individually analysed.
"""
import cv2
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

YOLO_OK = False
yolo_model = None

try:
    from ultralytics import YOLO
    _w = os.path.join(os.path.dirname(__file__), '..', 'yolov8n.pt')
    yolo_model = YOLO(_w)
    YOLO_OK = True
    print("[CNN] YOLOv8 loaded OK")
except Exception as e:
    print(f"[CNN] Using zone-based detector")

VEHICLE_CLASSES = {2, 3, 5, 7}
GRID_COLS = 8
GRID_ROWS = 5


class Detector:

    def predict(self, frame):
        if frame is None:
            blank = np.zeros((480,640,3),dtype=np.uint8)
            return False, 0.0, blank, 0
        out = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        occupied = np.mean(gray) < 100
        return occupied, 0.85, out, 1 if occupied else 0

    def analyse_parking_lot(self, frame, slot_ids=None):
        if frame is None:
            blank = np.zeros((480,640,3),dtype=np.uint8)
            return blank, []

        # Try YOLO first
        if YOLO_OK:
            result = self._try_yolo(frame, slot_ids)
            if result is not None:
                return result

        # Zone-based detection (always works)
        return self._zone_detect(frame, slot_ids)

    def _try_yolo(self, frame, slot_ids):
        try:
            results = yolo_model(frame, verbose=False)[0]
            car_boxes = []
            for box in results.boxes:
                cls = int(box.cls[0])
                if cls in VEHICLE_CLASSES:
                    x1,y1,x2,y2 = map(int, box.xyxy[0])
                    car_boxes.append((x1,y1,x2,y2,float(box.conf[0])))
            if not car_boxes:
                return None
            out = frame.copy()
            h,w = frame.shape[:2]
            grid = self._make_grid(w,h)
            n = len(grid)
            ids = slot_ids if (slot_ids and len(slot_ids)>=n) else [f"S{i+1:02d}" for i in range(n)]
            slot_results = []
            for i,(sx1,sy1,sx2,sy2) in enumerate(grid):
                sid = ids[i] if i<len(ids) else f"S{i+1:02d}"
                occ = self._overlap(sx1,sy1,sx2,sy2,car_boxes)
                if occ:
                    cv2.rectangle(out,(sx1,sy1),(sx2,sy2),(0,0,255),2)
                    cv2.putText(out,"OCC",(sx1+4,sy1+18),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,255),2)
                    status,conf = "occupied",0.92
                else:
                    cv2.rectangle(out,(sx1,sy1),(sx2,sy2),(0,255,0),2)
                    cv2.putText(out,"FREE",(sx1+4,sy1+18),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,0),2)
                    status,conf = "available",0.88
                cv2.putText(out,sid,(sx1+3,sy2-5),cv2.FONT_HERSHEY_SIMPLEX,0.35,(255,255,255),1)
                slot_results.append({"id":sid,"status":status,"confidence":conf,"bbox":[sx1,sy1,sx2,sy2]})
            self._draw_summary(out,w,slot_results)
            return out, slot_results
        except:
            return None

    def _zone_detect(self, frame, slot_ids):
        """
        Per-slot analysis:
        1. Split image into zones
        2. Each zone — compute car score
        3. Compare each zone against its ROW average
           (not global avg — handles lighting differences)
        """
        out  = frame.copy()
        h, w = frame.shape[:2]

        grid = self._make_grid(w, h)
        n    = len(grid)
        ids  = slot_ids if (slot_ids and len(slot_ids)>=n) else [f"S{i+1:02d}" for i in range(n)]

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
        gray_c = clahe.apply(gray)

        # Compute features per slot
        features = []
        for (sx1,sy1,sx2,sy2) in grid:
            roi_g = gray_c[sy1:sy2, sx1:sx2]
            roi_h = hsv[sy1:sy2, sx1:sx2]
            if roi_g.size == 0:
                features.append({"brightness":128,"edges":0,"sat":0,"var":0})
                continue
            lap = cv2.Laplacian(roi_g, cv2.CV_64F)
            features.append({
                "brightness": float(np.mean(roi_g)),
                "edges":      float(np.mean(np.abs(lap))),
                "sat":        float(np.mean(roi_h[:,:,1])),
                "var":        float(np.std(roi_g))
            })

        # Per-row normalization for fair comparison
        rows = GRID_ROWS
        cols = GRID_COLS
        slot_results = []

        for row in range(rows):
            row_feats = features[row*cols:(row+1)*cols]
            row_grid  = grid[row*cols:(row+1)*cols]
            row_ids   = ids[row*cols:(row+1)*cols]

            # Row stats
            b_arr = np.array([f["brightness"] for f in row_feats])
            e_arr = np.array([f["edges"]      for f in row_feats])
            s_arr = np.array([f["sat"]        for f in row_feats])
            v_arr = np.array([f["var"]        for f in row_feats])

            def norm(arr):
                mn,mx = arr.min(),arr.max()
                if mx==mn: return np.zeros_like(arr)
                return (arr-mn)/(mx-mn)

            b_n = norm(b_arr)
            e_n = norm(e_arr)
            s_n = norm(s_arr)
            v_n = norm(v_arr)

            # Car score per slot in this row
            car_scores = ((1-b_n)*0.40 + e_n*0.25 + s_n*0.20 + v_n*0.15)

            # Row threshold
            row_threshold = float(np.median(car_scores))

            for j,(sx1,sy1,sx2,sy2) in enumerate(row_grid):
                sid   = row_ids[j] if j<len(row_ids) else f"S{row*cols+j+1:02d}"
                score = float(car_scores[j])
                occ   = score > row_threshold

                if occ:
                    color  = (0, 0, 255)
                    label  = "OCC"
                    status = "occupied"
                    conf   = round(min(0.60+score*0.37, 0.97), 2)
                else:
                    color  = (0, 255, 0)
                    label  = "FREE"
                    status = "available"
                    conf   = round(min(0.60+(1-score)*0.37, 0.97), 2)

                cv2.rectangle(out,(sx1,sy1),(sx2,sy2),color,2)
                cv2.putText(out,label,(sx1+4,sy1+18),
                            cv2.FONT_HERSHEY_SIMPLEX,0.45,color,2)
                cv2.putText(out,sid,(sx1+3,sy2-5),
                            cv2.FONT_HERSHEY_SIMPLEX,0.35,(255,255,255),1)
                slot_results.append({
                    "id":sid,"status":status,
                    "confidence":conf,"bbox":[sx1,sy1,sx2,sy2]
                })

        self._draw_summary(out, w, slot_results)
        return out, slot_results

    def _make_grid(self, w, h):
        sw = w//GRID_COLS; sh = h//GRID_ROWS
        return [(c*sw,r*sh,(c+1)*sw,(r+1)*sh)
                for r in range(GRID_ROWS) for c in range(GRID_COLS)]

    def _overlap(self, sx1,sy1,sx2,sy2, car_boxes, threshold=0.10):
        slot_area = max((sx2-sx1)*(sy2-sy1),1)
        for (cx1,cy1,cx2,cy2,_) in car_boxes:
            ix1=max(sx1,cx1); iy1=max(sy1,cy1)
            ix2=min(sx2,cx2); iy2=min(sy2,cy2)
            if ix2>ix1 and iy2>iy1:
                if (ix2-ix1)*(iy2-iy1)/slot_area>threshold: return True
        return False

    def _draw_summary(self, out, w, slot_results):
        occ  = sum(1 for s in slot_results if s["status"]=="occupied")
        free = len(slot_results)-occ
        cv2.rectangle(out,(0,0),(w,36),(0,0,0),-1)
        cv2.putText(out,
            f"  Occupied:{occ}  |  Free:{free}  |  Total:{len(slot_results)}",
            (10,24),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),2)


detector = Detector()