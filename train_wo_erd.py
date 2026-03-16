from ultralytics import YOLO

if __name__ == "__main__":
    model_t = YOLO("yolo11s.pt")
    model = YOLO("yolo11s.pt")

    TRAIN_EP = 75
    WARM_UP_EP = int(TRAIN_EP / 4)

    model.train(data="/home/ultralytics/data.yaml", 
                epochs=TRAIN_EP, batch=1, imgsz=1280, do_ssl=True, 
                Continuous=model_t.model, 
                multi_scale=False, device=1,
                mosaic=1.0, 
                # cls=0.75, kl_box=1.15, cls_distill=1.0,
                cls=1.25, kl_box=1.55, cls_distill=1.55,
                warm_up_ssl_epoch=25, project='save_weights')