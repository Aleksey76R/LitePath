"""Модуль планирования поведения (Behavior Planning) на основе FSM."""

from pipelines.depth_estimator import estimate_distance

class PlannerFSM:
    def __init__(self):
        self.state = "CRUISE"
        self.target_speed = 2.0

    def update(self, detections, img_height=320):
        obstacle_detected = False

        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            bbox_height = y2-y1
            bbox_center_x = (x1 + x2) / 2

            in_center = 100 <= bbox_center_x <= 220

            dist = estimate_distance(bbox_height, img_height)
            
            if in_center and dist < 8.0:
                obstacle_detected = True
                break

        if obstacle_detected:
            self.state = "STOP"
        else:
            self.state = "CRUISE"

        if self.state == "STOP":
            speed = 0.0
            status = "ObstacleBlocked"
        else:
            speed = self.target_speed
            status = "OK"

        return {
            "speed_mps" : speed,
            "steer_angle_deg": 0.0,
            "status" : status
        }