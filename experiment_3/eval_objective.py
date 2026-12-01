"""
eval_objective.py

功能：
  复现 Johnson et al. 论文 Section 4.1 的定量评估方法。
  对指定实验目录下的模型，在一批内容图上计算目标函数值：
      L = λc * content_loss + λs * style_loss + λtv * tv_loss
  结果写入 runs/<exp_name>/eval_objective.json，并打印汇总表。

用法（训练完后随时运行）：
    python eval_objective.py \
        --style-image  /path/to/style.png \
        --content-dir  /path/to/content_imgs \
        --runs-dir     runs \
        --content-weight 1e5 \
        --style-weight   1e10 \
        --accel

    # 只评估指定实验：
    python eval_objective.py ... --only 01_baseline,07_full_model
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from torchvision import transforms

import utils
from transformer_net import TransformerNet
from vgg import Vgg16

# 与 run_all.py 保持一致，直接 import 实验矩阵
from run_all import EXPERIMENT_MATRIX


# ══════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════

def find_model(exp_dir: str) -> str | None:
    """在 runs/<exp_name>/models/ 下找最新的 .model 文件"""
    model_dir = os.path.join(exp_dir, "models")
    if not os.path.isdir(model_dir):
        return None
    candidates = [f for f in os.listdir(model_dir) if f.endswith(".model")]
    if not candidates:
        return None
    # 按文件修改时间取最新
    candidates.sort(key=lambda f: os.path.getmtime(os.path.join(model_dir, f)),
                    reverse=True)
    return os.path.join(model_dir, candidates[0])


def load_content_images(content_dir: str, device):
    """加载 content_dir 下所有图片，返回 [(filename, tensor), ...]"""
    SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.mul(255))
    ])
    items = []
    for fname in sorted(os.listdir(content_dir)):
        if os.path.splitext(fname)[1].lower() not in SUPPORTED_EXT:
            continue
        img    = utils.load_image(os.path.join(content_dir, fname))
        tensor = transform(img).unsqueeze(0).to(device)
        items.append((fname, tensor))
    return items


def compute_gram_style_targets(vgg, style_image_tensor, batch_size, device):
    """预计算风格图的 Gram 矩阵（与训练时完全一致）"""
    style_batch    = style_image_tensor.repeat(batch_size, 1, 1, 1).to(device)
    features_style = vgg(utils.normalize_batch(style_batch.clone()))
    gram_style     = [utils.gram_matrix(f) for f in features_style]
    return gram_style


# ══════════════════════════════════════════════════════════════
# 单实验评估
# ══════════════════════════════════════════════════════════════

def evaluate_experiment(exp_cfg: dict, args, vgg, gram_style,
                        content_items: list, device) -> dict:
    """
    对一个实验的模型，在所有内容图上计算目标函数值。
    返回包含每张图结果和汇总统计的字典。
    """
    exp_name = exp_cfg["exp_name"]
    exp_dir  = os.path.join(args.runs_dir, exp_name)
    model_path = find_model(exp_dir)

    if model_path is None:
        print(f"  ⚠️  [{exp_name}] 未找到模型文件，跳过")
        return {"exp_name": exp_name, "status": "no_model"}

    print(f"\n  📂 [{exp_name}] 加载模型：{model_path}")

    # ── 加载模型 ──────────────────────────────────────────────
    import re
    style_model = TransformerNet(
        use_cbam=exp_cfg.get("use_cbam", False),
        use_convnext=exp_cfg.get("use_convnext", False),
        use_hf_skip=exp_cfg.get("use_hf_skip", False),
    )
    state_dict = torch.load(model_path, map_location=device)
    for k in list(state_dict.keys()):
        if re.search(r'in\d+\.running_(mean|var)$', k):
            del state_dict[k]
    style_model.load_state_dict(state_dict)
    style_model.to(device).eval()

    mse_loss    = torch.nn.MSELoss()
    per_image   = []

    with torch.no_grad():
        for fname, content_tensor in content_items:
            output = style_model(content_tensor)

            # ── 特征提取 ──────────────────────────────────────
            features_y = vgg(utils.normalize_batch(output.clone()))
            features_x = vgg(utils.normalize_batch(content_tensor.clone()))

            # Content Loss
            c_loss = args.content_weight * mse_loss(
                features_y.relu2_2, features_x.relu2_2
            ).item()

            # Style Loss（Gram）
            s_loss = 0.
            for ft_y, gm_s in zip(features_y, gram_style):
                gm_y    = utils.gram_matrix(ft_y)
                s_loss += mse_loss(gm_y, gm_s[:1]).item()
            s_loss *= args.style_weight

            # TV Loss
            tv = utils.tv_loss(output).item() * args.tv_weight

            total = c_loss + s_loss + tv

            per_image.append({
                "file":          fname,
                "content_loss":  round(c_loss,  4),
                "style_loss":    round(s_loss,  4),
                "tv_loss":       round(tv,       6),
                "total_loss":    round(total,    4),
            })
            print(f"    {fname:<28} "
                  f"content={c_loss:.2e}  style={s_loss:.2e}  "
                  f"tv={tv:.2e}  total={total:.2e}")

    # ── 汇总统计 ──────────────────────────────────────────────
    def mean(key): return sum(r[key] for r in per_image) / len(per_image)

    result = {
        "exp_name":         exp_name,
        "model_path":       model_path,
        "status":           "ok",
        "image_count":      len(per_image),
        "avg_content_loss": round(mean("content_loss"), 4),
        "avg_style_loss":   round(mean("style_loss"),   4),
        "avg_tv_loss":      round(mean("tv_loss"),       6),
        "avg_total_loss":   round(mean("total_loss"),   4),
        "per_image":        per_image,
        "evaluated_at":     time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 写入实验目录
    out_path = os.path.join(exp_dir, "eval_objective.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  ✅ 结果已保存 → {out_path}")

    return result


# ══════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="目标函数值评估（训练后独立运行）")
    parser.add_argument("--style-image",     type=str,   required=True,
                        help="训练时使用的风格图路径")
    parser.add_argument("--content-dir",     type=str,   required=True,
                        help="内容图文件夹（与 batch_stylize 同一个文件夹即可）")
    parser.add_argument("--runs-dir",        type=str,   default="runs",
                        help="实验根目录，默认 runs/")
    parser.add_argument("--content-weight",  type=float, default=1e5)
    parser.add_argument("--style-weight",    type=float, default=1e10)
    parser.add_argument("--tv-weight",       type=float, default=0.0)
    parser.add_argument("--style-size",      type=int,   default=None)
    parser.add_argument("--accel",           action="store_true")
    parser.add_argument("--only",            type=str,   default=None,
                        help="只评估指定实验，逗号分隔")
    args = parser.parse_args()

    device = (torch.accelerator.current_accelerator()
              if args.accel else torch.device("cpu"))
    print(f"\n使用设备：{device}")

    # ── 过滤实验列表 ──────────────────────────────────────────
    experiments = EXPERIMENT_MATRIX
    if args.only:
        only_set    = set(args.only.split(","))
        experiments = [e for e in experiments if e["exp_name"] in only_set]

    # ── 预加载公共资源（所有实验共享，只加载一次）────────────
    print("加载 VGG 和风格图特征...")
    vgg = Vgg16(requires_grad=False).to(device)

    style_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.mul(255))
    ])
    style_img   = utils.load_image(args.style_image, size=args.style_size)
    style_tensor = style_transform(style_img).unsqueeze(0)
    gram_style   = compute_gram_style_targets(vgg, style_tensor, batch_size=1, device=device)

    print("加载内容图...")
    content_items = load_content_images(args.content_dir, device)
    print(f"共 {len(content_items)} 张内容图\n")

    if not content_items:
        print("ERROR: content_dir 下没有找到图片")
        return

    # ── 逐实验评估 ────────────────────────────────────────────
    all_results = []
    for exp_cfg in experiments:
        result = evaluate_experiment(exp_cfg, args, vgg, gram_style,
                                     content_items, device)
        all_results.append(result)

    # ── 最终对比汇总表 ────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"  {'实验名称':<28} {'avg_content':>12} {'avg_style':>14} {'avg_total':>12}")
    print(f"{'='*80}")
    for r in all_results:
        if r.get("status") != "ok":
            print(f"  {r['exp_name']:<28}  {'(跳过)'}")
            continue
        print(f"  {r['exp_name']:<28} "
              f"{r['avg_content_loss']:>12.4f} "
              f"{r['avg_style_loss']:>14.4f} "
              f"{r['avg_total_loss']:>12.4f}")
    print(f"{'='*80}\n")

    # 汇总也写一份到 runs/ 根目录
    summary_path = os.path.join(args.runs_dir, "eval_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"汇总报告 → {summary_path}")


if __name__ == "__main__":
    main()
