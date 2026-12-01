"""
neural_style.py

改动说明：
  1. [新增] --use-cbam / --use-convnext / --use-hf-skip 三个模块开关
  2. [新增] --style-loss-type  gram | adain  切换风格损失类型
  3. [新增] --tv-weight        TV Loss 权重（0 = 关闭，消融实验用）
  4. [改造] 训练主循环接入 ExperimentLogger
  5. [改造] checkpoint / 模型保存路径由 logger 统一管理
"""

import argparse
import os
import sys
import time
import re

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms
import torch.onnx

import utils
from transformer_net import TransformerNet
from vgg import Vgg16
from logger import ExperimentLogger

import random

def check_paths(args):
    pass  # 目录管理完全交给 ExperimentLogger

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark     = False

def train(args):
    # device = (torch.accelerator.current_accelerator()
    #           if args.accel else torch.device("cpu"))
    device = torch.device("cuda:0") if (args.accel and torch.cuda.is_available()) else torch.device("cpu")

    # ── 日志初始化 ────────────────────────────────────────────

    # exp_logger = ExperimentLogger(args, exp_name=getattr(args, 'exp_name', None))
    exp_logger = ExperimentLogger(
        args,
        exp_name=getattr(args, 'exp_name', None),
        exp_matrix_entry=getattr(args, 'exp_matrix_entry', None),   # ← 取出来传入
    )
    exp_logger.logger.info(f"Device: {device}")
    exp_logger.logger.info(
        f"模块配置 → CBAM={args.use_cbam} | "
        f"ConvNeXt={args.use_convnext} | "
        f"HF-Skip={args.use_hf_skip} | "
        f"StyleLoss={args.style_loss_type} | "
        f"TV-weight={args.tv_weight}"
    )
    if args.use_hf_skip:
        exp_logger.logger.info(
            f"HF-Skip 小波基 → e1: haar | e2: db2"
        )

    # np.random.seed(args.seed)
    # torch.manual_seed(args.seed)
    set_seed(args.seed)

    # ── 数据集 ────────────────────────────────────────────────
    transform = transforms.Compose([
        transforms.Resize(args.image_size),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.mul(255))
    ])
    train_dataset = datasets.ImageFolder(args.dataset, transform)
    """====================="""
    def worker_init_fn(worker_id):
        np.random.seed(args.seed + worker_id)
        random.seed(args.seed + worker_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        worker_init_fn=worker_init_fn,
        generator=torch.Generator().manual_seed(args.seed),
    )
    """==================="""
    # train_loader  = DataLoader(train_dataset, batch_size=args.batch_size)

    # ── 模型（三个开关传入）──────────────────────────────────
    transformer = TransformerNet(
        use_cbam=args.use_cbam,
        use_cbam_post=getattr(args, 'use_cbam_post', False),
        use_convnext=args.use_convnext,
        use_hf_skip=args.use_hf_skip,
        wt_type=getattr(args, 'wt_type', 'db1'),
    ).to(device)
    optimizer = Adam(transformer.parameters(), args.lr)
    mse_loss  = torch.nn.MSELoss()

    # ── VGG + 风格特征预计算 ──────────────────────────────────
    vgg = Vgg16(requires_grad=False).to(device)
    style_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.mul(255))
    ])
    style = utils.load_image(args.style_image, size=args.style_size)
    # style = style_transform(style).repeat(args.batch_size, 1, 1, 1).to(device)
    style = style_transform(style).unsqueeze(0).to(device)   # [1, 3, H, W]

    features_style = vgg(utils.normalize_batch(style.clone()))

    # Gram 矩阵（gram 模式用）
    gram_style = [utils.gram_matrix(f) for f in features_style]
    # 风格特征均值/方差（adain 模式用，直接保留原始特征）
    style_features_list = list(features_style)

    # ── 训练循环 ──────────────────────────────────────────────
    global_step = 0

    for e in range(args.epochs):
        transformer.train()
        agg_c, agg_s, agg_tv = 0., 0., 0.
        epoch_batches = 0
        count = 0

        for batch_id, (x, _) in enumerate(train_loader):
            n_batch = len(x)
            count  += n_batch
            optimizer.zero_grad()

            x = x.to(device)
            y = transformer(x)

            # y_norm = utils.normalize_batch(y.clone())
            # x_norm = utils.normalize_batch(x.clone())
            y_norm = utils.normalize_batch(y)
            x_norm = utils.normalize_batch(x)

            features_y = vgg(y_norm)
            features_x = vgg(x_norm)

            # Content Loss（固定用 relu2_2，与原论文一致）
            content_loss = args.content_weight * mse_loss(
                features_y.relu2_2, features_x.relu2_2
            )

            
            style_loss = 0.
            for ft_y, gm_s in zip(features_y, gram_style):
                gm_y = utils.gram_matrix(ft_y)
                # style_loss += mse_loss(gm_y, gm_s[:n_batch])
                #  expand 广播（从1张扩展到当前 batch 大小，不复制内存）
                style_loss += mse_loss(gm_y, gm_s.expand(n_batch, -1, -1))
            style_loss = args.style_weight * style_loss

            # TV Loss（权重为 0 时自动跳过，消融实验可控）
            tv = utils.tv_loss(y) * args.tv_weight

            total_loss = content_loss + style_loss + tv
            total_loss.backward()
            optimizer.step()

            agg_c  += content_loss.item()
            agg_s  += style_loss.item() if isinstance(style_loss, torch.Tensor) \
                      else style_loss
            agg_tv += tv.item()
            global_step  += 1
            epoch_batches += 1

            if (batch_id + 1) % args.log_interval == 0:
                n = batch_id + 1
                exp_logger.log_step(
                    epoch=e + 1, step=count, total_steps=len(train_dataset),
                    content_loss=agg_c / n, style_loss=agg_s / n,
                    tv_loss=agg_tv / n,
                    total_loss=(agg_c + agg_s + agg_tv) / n,
                    global_step=global_step
                )

            if (args.checkpoint_model_dir is not None and
                    (batch_id + 1) % args.checkpoint_interval == 0):
                transformer.eval().cpu()
                ckpt_path = exp_logger.get_checkpoint_path(e, batch_id + 1)
                torch.save(transformer.state_dict(), ckpt_path)
                exp_logger.logger.info(f"Checkpoint → {ckpt_path}")
                transformer.to(device).train()

        exp_logger.log_epoch_summary(
            epoch=e + 1,
            avg_content=agg_c / epoch_batches,
            avg_style=agg_s / epoch_batches,
            avg_tv=agg_tv / epoch_batches,
            avg_total=(agg_c + agg_s + agg_tv) / epoch_batches,
        )

    # ── 保存最终模型 ──────────────────────────────────────────
    transformer.eval().cpu()
    model_path = exp_logger.get_final_model_path(
        args.epochs, args.content_weight, args.style_weight
    )
    torch.save(transformer.state_dict(), model_path)
    exp_logger.logger.info(f"模型已保存 → {model_path}")
    exp_logger.finalize()

    return model_path   # 供 run_all.py 和 api.py 使用





"""================================="""
def stylize(args):
    """
    改动说明：
      - TransformerNet 初始化时传入三个模块开关
        （eval 子命令新增 --use-cbam / --use-convnext / --use-hf-skip）
      - 新增 batch_stylize()：供 run_all.py 训练后自动批量推理调用
    """
    # device = (torch.accelerator.current_accelerator()
    #           if args.accel else torch.device("cpu"))
    device = torch.device("cuda:0") if (args.accel and torch.cuda.is_available()) else torch.device("cpu")
    print(f"Using device: {device}")

    content_image = utils.load_image(args.content_image, scale=args.content_scale)
    content_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.mul(255))
    ])
    content_image = content_transform(content_image).unsqueeze(0).to(device)

    if args.model.endswith(".onnx"):
        output = stylize_onnx(content_image, args)
    else:
        with torch.no_grad():
            # 传入三个模块开关，保证结构与训练时一致
            style_model = TransformerNet(
                use_cbam=getattr(args, 'use_cbam', False),
                use_cbam_post=getattr(args, 'use_cbam_post', False),
                use_convnext=getattr(args, 'use_convnext', False),
                use_hf_skip=getattr(args, 'use_hf_skip', False),
                wt_type=getattr(args, 'wt_type', 'db1'),
            )
            state_dict = torch.load(args.model, map_location=device)
            for k in list(state_dict.keys()):
                if re.search(r'in\d+\.running_(mean|var)$', k):
                    del state_dict[k]
            style_model.load_state_dict(state_dict)
            style_model.to(device).eval()
            if args.export_onnx:
                assert args.export_onnx.endswith(".onnx")
                output = torch.onnx._export(
                    style_model, content_image, args.export_onnx, opset_version=11
                ).cpu()
            else:
                output = style_model(content_image).cpu()

    utils.save_image(args.output_image, output[0])



def batch_stylize(model_path: str, content_dir: str, output_dir: str,
                  use_cbam: bool = False,use_cbam_post=False, use_convnext: bool = False,
                  use_hf_skip: bool = False,wt_type: str = 'db1', accel: bool = False):
    """
    训练完成后批量推理接口，供 run_all.py 调用。
    新增：记录每张图推理耗时，汇总写入 output_dir/timing.json
    """
    import json
    SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # device = (torch.accelerator.current_accelerator()
    #           if accel else torch.device("cpu"))
    device = torch.device("cuda:0") if (accel and torch.cuda.is_available()) else torch.device("cpu")
    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        style_model = TransformerNet(
            use_cbam=use_cbam,
            use_cbam_post=use_cbam_post,
            use_convnext=use_convnext,
            use_hf_skip=use_hf_skip,
            wt_type=wt_type,
        )
        state_dict = torch.load(model_path, map_location=device)
        for k in list(state_dict.keys()):
            if re.search(r'in\d+\.running_(mean|var)$', k):
                del state_dict[k]
        style_model.load_state_dict(state_dict)
        style_model.to(device).eval()

        content_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.mul(255))
        ])

        img_files = [
            f for f in os.listdir(content_dir)
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXT
        ]
        if not img_files:
            print(f"  [batch_stylize] ⚠️  {content_dir} 下没有找到图片，跳过推理")
            return

        print(f"  [batch_stylize] 共 {len(img_files)} 张图，输出到 {output_dir}")

        # ── 推理 + 计时 ───────────────────────────────────────
        timing_records = []   # 每张图的计时结果
        total_start    = time.time()

        for fname in img_files:
            content_path  = os.path.join(content_dir, fname)
            stem, ext     = os.path.splitext(fname)
            output_path   = os.path.join(output_dir, f"{stem}_styled{ext}")

            content_image  = utils.load_image(content_path)
            content_tensor = content_transform(content_image).unsqueeze(0).to(device)

            # 推理前同步 GPU，保证计时准确
            if accel and torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()

            output = style_model(content_tensor).cpu()

            if accel and torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_ms = (time.time() - t0) * 1000   # 转毫秒，更直观

            utils.save_image(output_path, output[0])

            timing_records.append({
                "file":       fname,
                "elapsed_ms": round(elapsed_ms, 2),
                "output":     output_path,
            })
            print(f"    ✅ {fname:<30} {elapsed_ms:6.1f} ms → {output_path}")

        total_elapsed = time.time() - total_start

        # ── 汇总统计 ──────────────────────────────────────────
        all_ms   = [r["elapsed_ms"] for r in timing_records]
        summary  = {
            "model_path":      model_path,
            "device":          str(device),
            "image_count":     len(timing_records),
            "total_elapsed_s": round(total_elapsed, 3),
            "avg_ms":          round(sum(all_ms) / len(all_ms), 2),
            "min_ms":          round(min(all_ms), 2),
            "max_ms":          round(max(all_ms), 2),
            "per_image":       timing_records,
        }

        timing_path = os.path.join(output_dir, "timing.json")
        with open(timing_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n  [batch_stylize] 推理完成：共 {len(img_files)} 张")
        print(f"  平均耗时：{summary['avg_ms']} ms | "
              f"最快：{summary['min_ms']} ms | "
              f"最慢：{summary['max_ms']} ms")
        print(f"  计时报告 → {timing_path}")

"""================================"""


def stylize_onnx(content_image, args):
    assert not args.export_onnx
    import onnxruntime
    ort_session = onnxruntime.InferenceSession(args.model)
    def to_numpy(t):
        return t.detach().cpu().numpy() if t.requires_grad else t.cpu().numpy()
    ort_inputs = {ort_session.get_inputs()[0].name: to_numpy(content_image)}
    return torch.from_numpy(ort_session.run(None, ort_inputs)[0])


def main():
    main_arg_parser = argparse.ArgumentParser(description="fast-neural-style")
    subparsers = main_arg_parser.add_subparsers(title="subcommands", dest="subcommand")

    # ── train 子命令 ──────────────────────────────────────────
    p = subparsers.add_parser("train")
    p.add_argument("--epochs",               type=int,   default=2)
    p.add_argument("--batch-size",           type=int,   default=4)
    p.add_argument("--dataset",              type=str,   required=True)
    p.add_argument("--style-image",          type=str,   default="images/style-images/mosaic.jpg")
    p.add_argument("--save-model-dir",       type=str,   default="runs")
    p.add_argument("--checkpoint-model-dir", type=str,   default=None)
    p.add_argument("--image-size",           type=int,   default=256)
    p.add_argument("--style-size",           type=int,   default=None)
    p.add_argument("--accel",                action="store_true")
    p.add_argument("--seed",                 type=int,   default=42)
    p.add_argument("--content-weight",       type=float, default=1e5)
    p.add_argument("--style-weight",         type=float, default=1e10)
    p.add_argument("--lr",                   type=float, default=1e-3)
    p.add_argument("--log-interval",         type=int,   default=500)
    p.add_argument("--checkpoint-interval",  type=int,   default=2000)
    p.add_argument("--exp-name",             type=str,   default=None,
                   help="自定义实验名称，默认自动生成")
    # ── 新增：模块开关 ────────────────────────────────────────
    p.add_argument("--use-cbam",       action="store_true", help="启用 CBAM 注意力")
    p.add_argument("--use-convnext",   action="store_true", help="启用 ConvNeXt Block")
    p.add_argument("--use-hf-skip",    action="store_true", help="启用高频跳跃连接")
    p.add_argument("--style-loss-type",type=str, default="gram",
                   choices=["gram", "adain"], help="风格损失类型")
    p.add_argument("--tv-weight",      type=float, default=0.0,
                   help="TV Loss 权重，0 = 关闭")

    # ── eval 子命令 ───────────────────────────────────────────
    e = subparsers.add_parser("eval")
    e.add_argument("--content-image",  type=str,   required=True)
    e.add_argument("--content-scale",  type=float, default=None)
    e.add_argument("--output-image",   type=str,   required=True)
    e.add_argument("--model",          type=str,   required=True)
    e.add_argument("--export_onnx",    type=str,   default=None)
    e.add_argument("--accel",          action="store_true")
    # 新增：与训练时保持一致
    e.add_argument("--use-cbam",     action="store_true")
    e.add_argument("--use-convnext", action="store_true")
    e.add_argument("--use-hf-skip",  action="store_true")
    e.add_argument("--use-cbam-post", action="store_true")
    e.add_argument("--wt-type",       type=str, default="db1")

    args = main_arg_parser.parse_args()

    if args.subcommand is None:
        print("ERROR: specify either train or eval"); sys.exit(1)
    # if args.accel and not torch.accelerator.is_available():
    if args.accel and not torch.cuda.is_available():
        print("ERROR: accelerator not available"); sys.exit(1)

    if args.subcommand == "train":
        train(args)
    else:
        stylize(args)


if __name__ == "__main__":
    main()
