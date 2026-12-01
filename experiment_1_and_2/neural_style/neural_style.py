import argparse
import os
import sys
import time
import re
import logging
import matplotlib.pyplot as plt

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


# ─────────────────────────────────────────────
# 日志初始化
# ─────────────────────────────────────────────
def setup_logger(log_dir: str = None, log_level: int = logging.INFO) -> logging.Logger:
    """
    创建并配置 logger。
    - 始终输出到控制台（StreamHandler）
    - 若提供 log_dir，则同时写入带时间戳的日志文件（FileHandler）
    """
    logger = logging.getLogger("fast_neural_style")
    logger.setLevel(log_level)
    logger.handlers.clear()  # 防止重复添加 handler

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 控制台 Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件 Handler（可选）
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        log_file = os.path.join(log_dir, f"train_{timestamp}.log")
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.info(f"日志文件保存至: {log_file}")

    return logger


# 全局 logger（在 main 中初始化后各函数均可使用）
logger = logging.getLogger("fast_neural_style")


# ─────────────────────────────────────────────
# 损失曲线绘制  
# ─────────────────────────────────────────────
def plot_loss_curves(content_losses, style_losses, total_losses, save_dir: str):
    """
    绘制训练损失曲线并保存为 PNG。
    - content_losses / style_losses / total_losses: 每个 log_interval 记录一次的列表
    - save_dir: 图片保存目录（与模型同目录）
    """
    steps = list(range(1, len(total_losses) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Training Loss Curves", fontsize=14)

    for ax, values, title, color in zip(
        axes,
        [content_losses, style_losses, total_losses],
        ["Content Loss", "Style Loss", "Total Loss"],
        ["steelblue", "tomato", "seagreen"]
    ):
        ax.plot(steps, values, color=color, linewidth=1.5)
        ax.set_title(title)
        ax.set_xlabel("Log Step")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    # timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    # save_path = os.path.join(save_dir, f"loss_curve_{timestamp}.png")
    save_path = os.path.join(save_dir, f"loss_curve.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"损失曲线已保存至: {save_path}")

# ─────────────────────────────────────────────
# check_paths
# ─────────────────────────────────────────────
def check_paths(args):
    try:
        if not os.path.exists(args.save_model_dir):
            os.makedirs(args.save_model_dir)
            logger.info(f"创建模型保存目录: {args.save_model_dir}")
        if args.checkpoint_model_dir is not None and not os.path.exists(args.checkpoint_model_dir):
            os.makedirs(args.checkpoint_model_dir)
            logger.info(f"创建 checkpoint 目录: {args.checkpoint_model_dir}")
    except OSError as e:
        logger.error(f"目录创建失败: {e}")
        sys.exit(1)


# ─────────────────────────────────────────────
# train
# ─────────────────────────────────────────────
def train(args):
    if args.accel and torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    logger.info(f"使用设备: {device}")
    # ── 为本次实验创建独立的 log 子文件夹 ──────────────────
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    style_name = os.path.splitext(os.path.basename(args.style_image))[0]
    exp_name = f"{timestamp}_{style_name}_cw{args.content_weight:.0e}_sw{args.style_weight:.0e}"
    exp_log_dir = os.path.join(args.log_dir, exp_name)
    os.makedirs(exp_log_dir, exist_ok=True)

    for h in logger.handlers[:]:
        if isinstance(h, logging.FileHandler):
            logger.removeHandler(h)
            h.close()

    log_file = os.path.join(exp_log_dir, f"train_{timestamp}.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(file_handler)
    logger.info(f"本次实验日志目录: {exp_log_dir}")
    logger.info(f"实验日志文件: {log_file}")

    # 记录所有训练超参数
    logger.info("=" * 60)
    logger.info("训练参数汇总:")
    for k, v in vars(args).items():
        logger.info(f"  {k:25s} = {v}")
    logger.info("=" * 60)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    logger.info(f"随机种子已设置: {args.seed}")

    transform = transforms.Compose([
        transforms.Resize(args.image_size),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.mul(255))
    ])
    train_dataset = datasets.ImageFolder(args.dataset, transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size)
    logger.info(f"数据集加载完成: {len(train_dataset)} 张图片，batch_size={args.batch_size}")

    transformer = TransformerNet().to(device)
    optimizer = Adam(transformer.parameters(), args.lr)
    mse_loss = torch.nn.MSELoss()

    vgg = Vgg16(requires_grad=False).to(device)
    style_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.mul(255))
    ])
    style = utils.load_image(args.style_image, size=args.style_size)
    style = style_transform(style)
    style = style.repeat(args.batch_size, 1, 1, 1).to(device)
    logger.info(f"风格图像加载完成: {args.style_image}")

    features_style = vgg(utils.normalize_batch(style))
    gram_style = [utils.gram_matrix(y) for y in features_style]

    train_start_time = time.time()
    # ── 损失记录列表 ──
    record_content_losses = []
    record_style_losses   = []
    record_total_losses   = []

    for e in range(args.epochs):
        epoch_start_time = time.time()
        transformer.train()
        agg_content_loss = 0.
        agg_style_loss = 0.
        count = 0

        logger.info(f"{'─' * 60}")
        logger.info(f"Epoch [{e + 1}/{args.epochs}] 开始训练")

        for batch_id, (x, _) in enumerate(train_loader):
            n_batch = len(x)
            count += n_batch
            optimizer.zero_grad()

            x = x.to(device)
            y = transformer(x)

            y = utils.normalize_batch(y)
            x = utils.normalize_batch(x)

            features_y = vgg(y)
            features_x = vgg(x)

            content_loss = args.content_weight * mse_loss(features_y.relu2_2, features_x.relu2_2)

            # Cry 20260608: 对齐 Johnson原论文
            style_loss = 0.
            for ft_y, gm_s in zip(features_y, gram_style):
                gm_y = utils.gram_matrix(ft_y)
                C = ft_y.shape[1]
                # MSELoss 除以了 C^2，乘回来抵消
                style_loss += mse_loss(gm_y, gm_s[:n_batch, :, :])* (C ** 2)
            style_loss *= args.style_weight

            total_loss = content_loss + style_loss
            total_loss.backward()
            optimizer.step()

            agg_content_loss += content_loss.item()
            agg_style_loss += style_loss.item()

            # ── 定期打印损失日志 ──
            if (batch_id + 1) % args.log_interval == 0:
                avg_content = agg_content_loss / (batch_id + 1)
                avg_style   = agg_style_loss   / (batch_id + 1)
                avg_total   = (agg_content_loss + agg_style_loss) / (batch_id + 1)
                logger.info(
                    f"Epoch [{e+1}/{args.epochs}] "
                    f"[{count}/{len(train_dataset)}] | "
                    f"content: {avg_content:.6f} | "
                    f"style: {avg_style:.6f} | "
                    f"total: {avg_total:.6f}"
                )
                # ── 记录到列表 ← 新增 ──
                record_content_losses.append(avg_content)
                record_style_losses.append(avg_style)
                record_total_losses.append(avg_total)

            # ── Checkpoint 保存日志 ──
            if args.checkpoint_model_dir is not None and (batch_id + 1) % args.checkpoint_interval == 0:
                transformer.eval().cpu()
                ckpt_model_filename = f"ckpt_epoch_{e}_batch_id_{batch_id + 1}.pth"
                ckpt_model_path = os.path.join(args.checkpoint_model_dir, ckpt_model_filename)
                torch.save(transformer.state_dict(), ckpt_model_path)
                logger.info(f"Checkpoint 已保存: {ckpt_model_path}")
                transformer.to(device).train()

        epoch_elapsed = time.time() - epoch_start_time
        logger.info(
            f"Epoch [{e+1}/{args.epochs}] 完成 | "
            f"耗时: {epoch_elapsed:.1f}s | "
            f"avg_content: {agg_content_loss / max(batch_id+1,1):.6f} | "
            f"avg_style: {agg_style_loss / max(batch_id+1,1):.6f}"
        )

    # ── 保存最终模型 ──
    transformer.eval().cpu()
    # timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    save_model_filename = f"epoch_{args.epochs}_{timestamp}_{args.content_weight}_{args.style_weight}.model"
    save_model_path = os.path.join(args.save_model_dir, save_model_filename)
    torch.save(transformer.state_dict(), save_model_path)

    total_elapsed = time.time() - train_start_time
    logger.info(f"{'=' * 60}")
    logger.info(f"训练完成！总耗时: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    logger.info(f"模型已保存至: {save_model_path}")

    # ── 绘制并保存损失曲线 ← 新增 ──
    if record_total_losses:
        plot_loss_curves(record_content_losses, record_style_losses, record_total_losses, exp_log_dir)


# ─────────────────────────────────────────────
# stylize
# ─────────────────────────────────────────────
def stylize(args):
    if args.accel and torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    logger.info(f"使用设备: {device}")

    content_image = utils.load_image(args.content_image, scale=args.content_scale)
    content_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.mul(255))
    ])
    content_image = content_transform(content_image)
    content_image = content_image.unsqueeze(0).to(device)
    logger.info(f"内容图像加载完成: {args.content_image}")

    if args.model.endswith(".onnx"):
        logger.info("使用 ONNX Runtime 进行推理")
        output = stylize_onnx(content_image, args)
    else:
        with torch.no_grad():
            style_model = TransformerNet()
            state_dict = torch.load(args.model)
            # 移除旧版 InstanceNorm 中废弃的 running_* 键
            removed_keys = [k for k in list(state_dict.keys()) if re.search(r'in\d+\.running_(mean|var)$', k)]
            for k in removed_keys:
                del state_dict[k]
            if removed_keys:
                logger.warning(f"已从 checkpoint 中移除废弃键: {removed_keys}")

            style_model.load_state_dict(state_dict)
            style_model.to(device)
            style_model.eval()
            logger.info(f"模型加载完成: {args.model}")

            if args.export_onnx:
                assert args.export_onnx.endswith(".onnx"), "导出文件须以 .onnx 结尾"
                output = torch.onnx._export(
                    style_model, content_image, args.export_onnx, opset_version=11,
                ).cpu()
                logger.info(f"ONNX 模型已导出至: {args.export_onnx}")
            else:
                infer_start = time.time()
                output = style_model(content_image).cpu()
                logger.info(f"推理完成，耗时: {time.time() - infer_start:.3f}s")

    utils.save_image(args.output_image, output[0])
    logger.info(f"输出图像已保存至: {args.output_image}")


# ─────────────────────────────────────────────
# stylize_onnx（不变，仅保留）
# ─────────────────────────────────────────────
def stylize_onnx(content_image, args):
    assert not args.export_onnx
    import onnxruntime

    ort_session = onnxruntime.InferenceSession(args.model)

    def to_numpy(tensor):
        return tensor.detach().cpu().numpy() if tensor.requires_grad else tensor.cpu().numpy()

    ort_inputs = {ort_session.get_inputs()[0].name: to_numpy(content_image)}
    ort_outs = ort_session.run(None, ort_inputs)
    return torch.from_numpy(ort_outs[0])


# ─────────────────────────────────────────────
# main
# ─────────────────────────────────────────────
def main():
    main_arg_parser = argparse.ArgumentParser(description="parser for fast-neural-style")
    subparsers = main_arg_parser.add_subparsers(title="subcommands", dest="subcommand")

    train_arg_parser = subparsers.add_parser("train", help="parser for training arguments")
    train_arg_parser.add_argument("--epochs", type=int, default=2)
    train_arg_parser.add_argument("--batch-size", type=int, default=4)
    train_arg_parser.add_argument("--dataset", type=str, required=True)
    train_arg_parser.add_argument("--style-image", type=str, default="images/style-images/mosaic.jpg")
    train_arg_parser.add_argument("--save-model-dir", type=str, required=True)
    train_arg_parser.add_argument("--checkpoint-model-dir", type=str, default=None)
    train_arg_parser.add_argument("--image-size", type=int, default=256)
    train_arg_parser.add_argument("--style-size", type=int, default=None)
    train_arg_parser.add_argument("--accel", action="store_true")
    train_arg_parser.add_argument("--seed", type=int, default=42)
    train_arg_parser.add_argument("--content-weight", type=float, default=1e5)
    train_arg_parser.add_argument("--style-weight", type=float, default=1e10)
    train_arg_parser.add_argument("--lr", type=float, default=1e-3)
    train_arg_parser.add_argument("--log-interval", type=int, default=500)
    train_arg_parser.add_argument("--checkpoint-interval", type=int, default=2000)
    # ↓ 新增：日志目录参数
    train_arg_parser.add_argument("--log-dir", type=str, default="logs",
                                  help="日志文件保存目录，默认为 ./logs")

    eval_arg_parser = subparsers.add_parser("eval", help="parser for evaluation/stylizing arguments")
    eval_arg_parser.add_argument("--content-image", type=str, required=True)
    eval_arg_parser.add_argument("--content-scale", type=float, default=None)
    eval_arg_parser.add_argument("--output-image", type=str, required=True)
    eval_arg_parser.add_argument("--model", type=str, required=True)
    eval_arg_parser.add_argument("--export_onnx", type=str)
    eval_arg_parser.add_argument("--accel", action="store_true")
    eval_arg_parser.add_argument("--log-dir", type=str, default=None,
                                 help="日志文件保存目录（eval 模式可选）")

    args = main_arg_parser.parse_args()

    if args.subcommand is None:
        print("ERROR: specify either train or eval")
        sys.exit(1)

    # ── 初始化 logger（在解析参数后立即执行）──
    # log_dir = getattr(args, "log_dir", None)
    setup_logger(log_dir=None)

    if args.accel and not torch.cuda.is_available():
        logger.error("加速器不可用，请使用 CPU 模式运行")
        sys.exit(1)
    if not args.accel and torch.cuda.is_available():
        logger.warning("检测到可用 GPU，可添加 --accel 参数以启用加速")

    if args.subcommand == "train":
        check_paths(args)
        train(args)
    else:
        stylize(args)


if __name__ == "__main__":
    main()
