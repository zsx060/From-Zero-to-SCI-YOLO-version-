import warnings
warnings.filterwarnings('ignore')
import argparse, yaml, copy
from ultralytics.models.yolo.detect.distill import DetectionDistiller
# from ultralytics.models.yolo.segment.distill import SegmentationDistiller
# from ultralytics.models.yolo.pose.distill import PoseDistiller
# from ultralytics.models.yolo.obb.distill import OBBDistiller

if __name__ == '__main__':
    param_dict = {
        # origin
        'model': 'improve_model/yolov11m-MobileNetv4.yaml',
        'data':'data.yaml',
        'imgsz': 640,
        'epochs': 300,
        'batch': 16,
        'workers': 8,
        'cache': True,
        'optimizer': 'SGD',
        'device': '0',
        'close_mosaic': 20,
        # 'amp': False, # 如果蒸馏损失为nan，请把amp设置为False
        'project':'runs/distill',
        'name':'yolov11n-chsim-exp1',
        
        # distill
        'prune_model': False,
        'teacher_weights': 'runs/detect/train/weights/best.pt',
        'teacher_cfg': 'model_distill/yolo11m.yaml',
        'kd_loss_type': 'all',
        'kd_loss_decay': 'constant',
        
        'logical_loss_type': 'BCKD',
        'logical_loss_ratio': 0.8,
        
        'teacher_kd_layers': '4,6,9',
        'student_kd_layers': '0-2, 0-3, 0-4',
        'feature_loss_type': 'cwd',
        'feature_loss_ratio': 0.5
    }
    
    model = DetectionDistiller(overrides=param_dict)
    # model = SegmentationDistiller(overrides=param_dict)
    # model = PoseDistiller(overrides=param_dict)
    # model = OBBDistiller(overrides=param_dict)
    model.distill()