from ultralytics import YOLO,settings
import os

settings.update({"datasets_dir": "/home/ai_team/myenv_ai/deekshant/dataset"})
model = YOLO(r"/home/ai_team/myenv_ai/deekshant/models/training_file_new/new_model_train_v2_multi_gpu/weights/best.pt")
project_path = r"/home/ai_team/myenv_ai/deekshant/models/training_file_new2"
os.makedirs(project_path, exist_ok=True)

model.train(
    data=r'/home/ai_team/myenv_ai/deekshant/dataset/dataset2/data.yaml',
    epochs=300,
    imgsz=640,
    batch=4,                 
    workers=0,
    pretrained=True,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    cos_lr=True,
    weight_decay=0.0005,
    momentum=0.9,
    amp=True,
    scale=0.5,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    degrees=10, translate=0.1, shear=0.0,
    mosaic=1.0, mixup=0.5,
    close_mosaic=20,
    patience=100,
    project=project_path,
    name='new_model_train_v2_multi_gpu',
    exist_ok=True,
    save=True, plots=True,
    device=[0, 1]          
)
