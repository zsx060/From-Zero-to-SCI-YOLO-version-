from ultralytics.models import YOLO
 
 
if __name__ == '__main__':
    model = YOLO(model='runs/distill/yolov11n-chsim-exp112/weights/best.pt')
    model.val(data='data.yaml',batch=32, device='0', imgsz=640, workers=8)
