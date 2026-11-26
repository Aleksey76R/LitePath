"""Тесты для планировщика поведения (FSM)."""
from pipelines.planner import PlannerFSM

def test_cruise_when_empty():
    planner = PlannerFSM()
    result = planner.update(detections=[])
    
    assert result["status"] == "OK"
    assert result["speed_mps"] == 2.0

def test_stop_when_obstacle_in_center():
    planner = PlannerFSM()
    
    detections = [
        {'bbox': (100, 50, 220, 250), 'class_name': 'automobile', 'confidence': 0.9}
    ]
    
    result = planner.update(detections, img_height=320)
    
    assert result["status"] == "ObstacleBlocked"
    assert result["speed_mps"] == 0.0

def test_cruise_when_obstacle_on_side():
    planner = PlannerFSM()
    
    detections = [
        {'bbox': (10, 50, 50, 250), 'class_name': 'automobile', 'confidence': 0.9}
    ]
    
    result = planner.update(detections, img_height=320)
    
    assert result["status"] == "OK"
    assert result["speed_mps"] == 2.0