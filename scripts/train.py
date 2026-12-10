import argparse
import csv
import itertools
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.dataset import UnpairedMaskDataset
from losses.objectives import GANLoss, alpha_align, alpha_edge, background_l1, cycle_l1, object_gan
from mask.compose import compose, soften_mask
from models.cyclegan import CycleGAN
from utils.io import load_yaml, save_image, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    parser.add_argument("--stage", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--resume", default="")
    parser.add_argument("--start-epoch", type=int, default=0)
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    ds = UnpairedMaskDataset(cfg["data_root"], cfg.get("mask_root"), "train", cfg["image_size"])
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"])
    guided = args.stage >= 3
    net = CycleGAN(guided=guided).to(device)
    start_epoch = args.start_epoch
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        net.load_state_dict(state["net"])
        if args.start_epoch == 0:
            start_epoch = int(state.get("epoch", -1)) + 1
    gan_loss = GANLoss()
    opt_g = torch.optim.Adam(
        itertools.chain(net.G_AB.parameters(), net.G_BA.parameters()),
        lr=cfg["lr"], betas=(cfg["beta1"], 0.999),
    )
    opt_d = torch.optim.Adam(
        itertools.chain(net.D_A.parameters(), net.D_B.parameters()),
        lr=cfg["lr"], betas=(cfg["beta1"], 0.999),
    )
    ckpt_dir = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    preview = Path(cfg["result_dir"]) / f"stage{args.stage}"
    if not args.no_preview:
        preview.mkdir(parents=True, exist_ok=True)
    loss_path = Path(cfg["result_dir"]) / "losses.csv"
    loss_path.parent.mkdir(parents=True, exist_ok=True)
    loss_fields = [
        "epoch", "steps", "g_total", "d_total", "g_adversarial",
        "cycle", "identity", "background", "alpha", "edge", "object",
        "nonempty_mask_a", "nonempty_mask_b",
    ]
    write_loss_header = not loss_path.exists() or loss_path.stat().st_size == 0
    lam_alpha = cfg.get("lambda_alpha", 10.0)
    lam_edge = cfg.get("lambda_edge", 2.0)
    lam_obj = cfg.get("lambda_obj", 1.0)
    warned_empty = False

    def guided_forward(generator, src, mask):
        _blended, rgb, alpha = generator(src, mask)
        return compose(src, rgb, mask), rgb, alpha

    for epoch in range(start_epoch, cfg["epochs"]):
        pbar = tqdm(loader, desc=f"stage{args.stage} epoch {epoch}")
        epoch_totals = {field: 0.0 for field in loss_fields if field not in ("epoch", "steps")}
        epoch_steps = 0
        for step, batch in enumerate(pbar):
            if "A" not in batch or "B" not in batch:
                continue
            real_a = batch["A"].to(device)
            real_b = batch["B"].to(device)
            mask_a = soften_mask(batch["A_mask"].to(device), cfg["soft_mask_blur"])
            mask_b = soften_mask(batch["B_mask"].to(device), cfg["soft_mask_blur"])
            if args.stage >= 2 and not warned_empty and min(float(mask_a.sum()), float(mask_b.sum())) < 1e-4:
                print("warning: empty mask in this batch; run extract_masks.py before stage 2 or 3")
                warned_empty = True

            if guided:
                fake_b, rgb_b, alpha_ab = guided_forward(net.G_AB, real_a, mask_a)
                fake_a, rgb_a, alpha_ba = guided_forward(net.G_BA, real_b, mask_b)
                rec_a = guided_forward(net.G_BA, fake_b, mask_a)[0]
                rec_b = guided_forward(net.G_AB, fake_a, mask_b)[0]
                idt_a = guided_forward(net.G_BA, real_a, mask_a)[1]
                idt_b = guided_forward(net.G_AB, real_b, mask_b)[1]
                judged_b, judged_a = rgb_b, rgb_a
            else:
                raw_b = net.G_AB(real_a)
                raw_a = net.G_BA(real_b)
                if args.stage >= 2:
                    fake_b = compose(real_a, raw_b, mask_a)
                    fake_a = compose(real_b, raw_a, mask_b)
                else:
                    fake_b, fake_a = raw_b, raw_a
                rec_a = net.G_BA(fake_b)
                rec_b = net.G_AB(fake_a)
                idt_a = net.G_BA(real_a)
                idt_b = net.G_AB(real_b)
                judged_b, judged_a = fake_b, fake_a

            pred_fake_b = net.D_B(judged_b)
            pred_fake_a = net.D_A(judged_a)
            opt_g.zero_grad()
            loss_g_adv = gan_loss(pred_fake_b, True) + gan_loss(pred_fake_a, True)
            loss_cycle = cycle_l1(rec_a, real_a) + cycle_l1(rec_b, real_b)
            loss_identity = cycle_l1(idt_a, real_a) + cycle_l1(idt_b, real_b)
            loss_bg = real_a.new_zeros(())
            loss_alpha = real_a.new_zeros(())
            loss_edge = real_a.new_zeros(())
            loss_obj = real_a.new_zeros(())
            loss_g = loss_g_adv
            loss_g = loss_g + cfg["lambda_cycle"] * loss_cycle
            loss_g = loss_g + cfg["lambda_identity"] * loss_identity
            if args.stage == 2:
                loss_bg = (
                    background_l1(fake_b, real_a, mask_a) + background_l1(fake_a, real_b, mask_b)
                )
                loss_g = loss_g + cfg["lambda_bg"] * loss_bg
            elif guided:
                loss_bg = background_l1(rgb_b, real_a, mask_a) + background_l1(rgb_a, real_b, mask_b)
                loss_alpha = alpha_align(alpha_ab, mask_a) + alpha_align(alpha_ba, mask_b)
                loss_edge = alpha_edge(alpha_ab, mask_a) + alpha_edge(alpha_ba, mask_b)
                loss_obj = object_gan(pred_fake_b, True, mask_a) + object_gan(pred_fake_a, True, mask_b)
                loss_g = loss_g + cfg["lambda_bg"] * loss_bg
                loss_g = loss_g + lam_alpha * loss_alpha + lam_edge * loss_edge + lam_obj * loss_obj
            loss_g.backward()
            opt_g.step()

            opt_d.zero_grad()
            loss_d = gan_loss(net.D_A(real_a), True) + gan_loss(net.D_A(judged_a.detach()), False)
            loss_d = loss_d + gan_loss(net.D_B(real_b), True) + gan_loss(net.D_B(judged_b.detach()), False)
            loss_d.backward()
            opt_d.step()
            pbar.set_postfix(G=float(loss_g), D=float(loss_d))
            batch_values = {
                "g_total": loss_g,
                "d_total": loss_d,
                "g_adversarial": loss_g_adv,
                "cycle": loss_cycle,
                "identity": loss_identity,
                "background": loss_bg,
                "alpha": loss_alpha,
                "edge": loss_edge,
                "object": loss_obj,
                "nonempty_mask_a": (mask_a.flatten(1).sum(1) > 0).float().mean(),
                "nonempty_mask_b": (mask_b.flatten(1).sum(1) > 0).float().mean(),
            }
            for field, value in batch_values.items():
                epoch_totals[field] += float(value.detach())
            epoch_steps += 1
            if step == 0 and not args.no_preview:
                save_image(fake_b, preview / f"epoch_{epoch:03d}.png")

        if epoch_steps:
            row = {"epoch": epoch + 1, "steps": epoch_steps}
            row.update({field: value / epoch_steps for field, value in epoch_totals.items()})
            with loss_path.open("a", newline="", encoding="utf-8") as loss_file:
                writer = csv.DictWriter(loss_file, fieldnames=loss_fields)
                if write_loss_header:
                    writer.writeheader()
                    write_loss_header = False
                writer.writerow(row)

        torch.save(
            {"net": net.state_dict(), "epoch": epoch, "stage": args.stage, "guided": guided},
            ckpt_dir / f"stage{args.stage}_latest.pth",
        )


if __name__ == "__main__":
    main()
