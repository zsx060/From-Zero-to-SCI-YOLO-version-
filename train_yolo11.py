import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('improve_model/yolov11-CGAFusion.yaml')
    # model.load('yolo11m.pt') # loading pretrain weights
    model.train(data='data.yaml',
                cache=False,
                imgsz=640,
                epochs=1,
                batch=2,
                close_mosaic=20,
                workers=8,
                device='0',
                optimizer='SGD', # using SGD
                # resume='', # last.pt path
                amp=False, # close amp
                # fraction=0.2,
                )
    
# import argparse
# from ultralytics import YOLO
# # from ultralytics import RTDETR

# def main(opt):
#     yaml = opt.cfg 
#     model = YOLO(yaml) # 直接加载yaml文件训练
#     # model = YOLO(weights)  # 直接加载权重文件进行训练
#     # model = YOLO(yaml).load(weights) # 加载yaml配置文件的同时，加载权重进行训练

#     model.info()
#     results = model.train(data='data.yaml',  # 训练参数均可以重新设置
#                         epochs=100, 
#                         imgsz=640, 
#                         workers=8, 
#                         batch=4,
#                         amp=False,    
#                         )

# def parse_opt(known=False):
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--cfg', type=str, default='improve_model/yolov11m-SDI.yaml', help='initial weights path')
#     parser.add_argument('--weights', type=str, default='', help='')

#     opt = parser.parse_known_args()[0] if known else parser.parse_args()
#     return opt

# if __name__ == "__main__":
#     opt = parse_opt()
#     main(opt)