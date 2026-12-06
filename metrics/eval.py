import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def background_metrics(src, pred, mask):
    obj = mask >= 0.5
    bg = ~obj
    # Copy the source object into the prediction so PSNR/SSIM only see the background.
    pred_bg = pred.copy()
    pred_bg[obj] = src[obj]
    if bg.sum() == 0:
        bg_l1, psnr, ssim = 0.0, 0.0, 0.0
    else:
        bg_l1 = float(np.mean(np.abs(src[bg] - pred[bg])))
        psnr = float(peak_signal_noise_ratio(src, pred_bg, data_range=1.0))
        ssim = float(structural_similarity(src, pred_bg, channel_axis=2, data_range=1.0, win_size=7))
    fg_l1 = float(np.mean(np.abs(src[obj] - pred[obj]))) if obj.sum() else 0.0
    return {"psnr": psnr, "ssim": ssim, "l1": bg_l1, "fg_l1": fg_l1}
