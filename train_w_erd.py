from ultralytics import YOLO
if __name__ == "__main__":

    # Load directly from the .pt checkpoint so that YOLO sets self.ckpt correctly.
    # When YOLO("file.pt") is used, self.ckpt is populated and model.py line 806
    #   weights = self.model if self.ckpt else None
    # correctly passes the pretrained weights into get_model() → DetectionModelErd.load().
    #
    # WRONG approach (weights silently discarded):
    #   model = YOLO("yolov8m.yaml")                              # self.ckpt = None
    #   model.model.load_state_dict(ckpt["model"].state_dict())   # loads into model.model
    #   model.train(...)   # get_model(weights=None) → fresh random model !!
    model   = YOLO("../erd_seq_fire_smoke_hel.pt")   # self.ckpt is set → weights pass through
    model_t = YOLO("../erd_seq_fire_smoke_hel.pt")   # teacher model (unchanged)

    TRAIN_EP    = 75
    WARM_UP_EP  = int(TRAIN_EP / 4)   # SSL warm-up epochs

    # Contrastive schedule — tuned for pretrained starting weights:
    # backbone is already meaningful → projection head converges faster
    # so warmup/ramp can be shorter than the default (5/10) for random init
    CONTRASTIVE_TOPK      = 4     # max GT boxes sampled per FPN level
    CONTRASTIVE_WARMUP    = 2     # epochs to skip contrastive (proj head cold-start)
    CONTRASTIVE_RAMP      = 5     # epochs to linearly ramp weight + anneal τ
    CONTRASTIVE_TAU_INIT  = 0.3   # warm starting τ (lower than default 0.5 because
                                  # pretrained features are already somewhat structured)

    model.train(data="/home/ultralytics/data.yaml",
                epochs=TRAIN_EP, batch=4, imgsz=1280, do_ssl=True,
                Continuous=model_t.model,
                multi_scale=False, device=0,
                mosaic=1.0,
                do_contrastive=True,
                contrastive_topk=CONTRASTIVE_TOPK,
                contrastive_warmup=CONTRASTIVE_WARMUP,
                contrastive_ramp=CONTRASTIVE_RAMP,
                contrastive_tau_init=CONTRASTIVE_TAU_INIT,
                # cls=0.75, kl_box=1.15, cls_distill=1.0,
                cls=1.25, kl_box=1.55, cls_distill=1.55,
                warm_up_ssl_epoch=0, project='sahi_weights',
               )
