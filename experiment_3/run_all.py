"""
run_all.py

改动说明：
  1. [改造] EXPERIMENT_MATRIX 每个条目支持覆盖任意公共超参
             （如 batch_size、lr、content_weight 等），
             未填写的超参自动沿用命令行默认值
  2. [改造] build_args 合并顺序：命令行默认值 → 实验配置覆盖
             实验配置里的任何 key 都可以覆盖公共参数
  3. [保留] --resume / --no-resume 断点续跑
  4. [保留] --only 只跑指定实验
"""

import argparse
import json
import os
import sys
import time
import traceback
from types import SimpleNamespace

from neural_style import train, batch_stylize 


# ══════════════════════════════════════════════════════════════
# 实验矩阵
# ──────────────────────────────────────────────────────────────
# 每个实验字典中：
#   - exp_name / use_cbam / use_convnext / use_hf_skip /
#     style_loss_type / tv_weight  是实验专属字段
#   - 任何公共超参（batch_size / lr / epochs / content_weight /
#     style_weight / image_size 等）都可以在这里覆盖，
#     未填写则沿用命令行传入的值
# ══════════════════════════════════════════════════════════════
EXPERIMENT_MATRIX = [
    # {
    #     "exp_name":        "01_baseline",
    #     "use_cbam":        False,
    #     "use_cbam_post":   False,
    #     "use_convnext":    False,
    #     "use_hf_skip":     False,
    #     "style_loss_type": "gram",
    #     "tv_weight":       0.0,
    # },
    # {
    #     "exp_name":        "02_cbam_only",
    #     "use_cbam":        True,
    #     "use_cbam_post":   False,
    #     "use_convnext":    False,
    #     "use_hf_skip":     False,
    #     "style_loss_type": "gram",
    #     "tv_weight":       0.0,
    #     "batch_size":      32,          
    # },
    # {
    #     "exp_name":        "03_convnext_only",
    #     "use_cbam":        False,
    #     "use_cbam_post":   False,
    #     "use_convnext":    True,
    #     "use_hf_skip":     False,
    #     "style_loss_type": "gram",
    #     "tv_weight":       0.0,
    #     "batch_size":      32,
    # },
    # {
    #     "exp_name":        "04_hf_skip_db1",
    #     "use_cbam":        False,
    #     "use_cbam_post":   False,
    #     "use_convnext":    False,
    #     "use_hf_skip":     True,
    #     "style_loss_type": "gram",
    #     "tv_weight":       0.0,
    #     "batch_size":      32,
    # },
    # {
    #     "exp_name":        "05_tv_loss_ablation",
    #     "use_cbam":        False,
    #     "use_cbam_post":   False,
    #     "use_convnext":    False,
    #     "use_hf_skip":     False,
    #     "style_loss_type": "gram",
    #     "tv_weight":       1e-2,
    #     "batch_size":      32,
    # },
    # ── 新增：CBAM 位置消融 ──────────────────────────────────
    # {
    #     "exp_name":        "06_cbam_post",
    #     "use_cbam":        False,
    #     "use_cbam_post":   True,
    #     "use_convnext":    False,
    #     "use_hf_skip":     False,
    #     "style_loss_type": "gram",
    #     "tv_weight":       0.0,
    #     "batch_size":      32,
    # },
    # {
    #     "exp_name":        "ty2_hf_skip_db2",
    #     "use_cbam":        False,
    #     "use_cbam_post":   False,
    #     "use_convnext":    False,
    #     "use_hf_skip":     True,
    #     "style_loss_type": "gram",
    #     "tv_weight":       0.0,
    #     "wt_type": "db2",
    #     "batch_size":      4,
    # },
    # {
    #     "exp_name":        "ty2_hf_skip_db4",
    #     "use_cbam":        False,
    #     "use_cbam_post":   False,
    #     "use_convnext":    False,
    #     "use_hf_skip":     True,
    #     "style_loss_type": "gram",
    #     "tv_weight":       0.0,
    #     "wt_type": "db4",
    #     "batch_size":      4,
    # },
    # {
    #     "exp_name":        "ty2_hf_skip_sym4",
    #     "use_cbam":        False,
    #     "use_cbam_post":   False,
    #     "use_convnext":    False,
    #     "use_hf_skip":     True,
    #     "style_loss_type": "gram",
    #     "tv_weight":       0.0,
    #     "wt_type": "sym4",
    #     "batch_size":      4,
    # },
    # {
    #     "exp_name":        "ty2_hf_skip_coif2",
    #     "use_cbam":        False,
    #     "use_cbam_post":   False,
    #     "use_convnext":    False,
    #     "use_hf_skip":     True,
    #     "style_loss_type": "gram",
    #     "tv_weight":       0.0,
    #     "wt_type": "coif2",
    #     "batch_size":      4,
    # },
    # {
    #     "exp_name":        "hf_skip_db1",
    #     "use_cbam":        False,
    #     "use_cbam_post":   False,
    #     "use_convnext":    False,
    #     "use_hf_skip":     True,
    #     "style_loss_type": "gram",
    #     "tv_weight":       0.0,
    #     "batch_size":      32,
    # },
    {
        "exp_name":        "hf_skip_haar_db2_ty1",
        "use_cbam":        False,
        "use_cbam_post":   False,
        "use_convnext":    False,
        "use_hf_skip":     True,
        "style_loss_type": "gram",
        "tv_weight":       0.0,
        "batch_size":      4,
        # wt_type 不再控制 hf_skip，e1=haar / e2=db2 已在网络内固定
    },
    
]


def _status_path(save_model_dir: str, exp_name: str) -> str:
    return os.path.join(save_model_dir, exp_name, "status.json")


def _read_status(save_model_dir: str, exp_name: str) -> str:
    path = _status_path(save_model_dir, exp_name)
    if not os.path.exists(path):
        return "pending"
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("status", "pending")


def _write_status(save_model_dir: str, exp_name: str,
                  status: str, extra: dict = None):
    path = _status_path(save_model_dir, exp_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"status": status, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if extra:
        payload.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def build_args(base_args: argparse.Namespace, exp_cfg: dict) -> SimpleNamespace:
    merged = vars(base_args).copy()
    merged.update(exp_cfg)
    return SimpleNamespace(**merged)


def main():
    parser = argparse.ArgumentParser(description="一键运行所有消融实验")

    # ── 公共训练参数 ──────────────────────────────────────────
    parser.add_argument("--dataset",              type=str,   required=True)
    parser.add_argument("--style-image",          type=str,   required=True)
    parser.add_argument("--epochs",               type=int,   default=2)
    parser.add_argument("--batch-size",           type=int,   default=4)
    parser.add_argument("--image-size",           type=int,   default=256)
    parser.add_argument("--style-size",           type=int,   default=None)
    parser.add_argument("--content-weight",       type=float, default=1e5)
    parser.add_argument("--style-weight",         type=float, default=1e10)
    parser.add_argument("--lr",                   type=float, default=1e-3)
    parser.add_argument("--seed",                 type=int,   default=42)
    parser.add_argument("--log-interval",         type=int,   default=500)
    parser.add_argument("--checkpoint-interval",  type=int,   default=2000)
    parser.add_argument("--checkpoint-model-dir", type=str,   default=None)
    parser.add_argument("--save-model-dir",       type=str,   default="runs")
    parser.add_argument("--accel",                action="store_true")

    # ✅ 新增：预设内容图文件夹，不传则跳过推理
    parser.add_argument("--content-dir",  type=str, default=None,
                        help="预设内容图文件夹路径，每个实验训练完后自动批量推理，"
                             "结果存入 runs/<exp_name>/stylized/，不传则跳过")

    # ── 断点续跑 ──────────────────────────────────────────────
    parser.add_argument("--resume",       dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume",    dest="resume", action="store_false")
    parser.add_argument("--retry-failed", action="store_true")

    # ── 只跑指定实验 ──────────────────────────────────────────
    parser.add_argument("--only", type=str, default=None,
                        help="只运行指定实验，逗号分隔，如 '01_baseline,07_full_model'")

    base_args = parser.parse_args()

    # ── 过滤实验列表 ──────────────────────────────────────────
    experiments = EXPERIMENT_MATRIX
    if base_args.only:
        only_set    = set(base_args.only.split(","))
        experiments = [e for e in experiments if e["exp_name"] in only_set]
        if not experiments:
            print(f"ERROR: 未找到匹配的实验名，可选：{[e['exp_name'] for e in EXPERIMENT_MATRIX]}")
            sys.exit(1)

    total   = len(experiments)
    results = []

    print(f"\n{'='*60}")
    print(f"  共 {total} 个实验待运行")
    print(f"  断点续跑：{'开启' if base_args.resume else '关闭'}")
    print(f"  训练后推理：{'开启 → ' + base_args.content_dir if base_args.content_dir else '关闭'}")
    print(f"{'='*60}\n")

    for idx, exp_cfg in enumerate(experiments, 1):
        exp_name = exp_cfg["exp_name"]

        # ── 断点续跑判断 ──────────────────────────────────────
        if base_args.resume:
            status = _read_status(base_args.save_model_dir, exp_name)
            if status == "done":
                print(f"[{idx}/{total}] ⏭  {exp_name} 已完成，跳过")
                results.append({"exp_name": exp_name, "status": "⏭ 跳过(done)", "elapsed": "-"})
                continue
            if status == "failed" and not base_args.retry_failed:
                print(f"[{idx}/{total}] ⚠️  {exp_name} 上次失败，跳过（用 --retry-failed 重跑）")
                results.append({"exp_name": exp_name, "status": "⚠️ 跳过(failed)", "elapsed": "-"})
                continue

        print(f"\n[{idx}/{total}] 开始实验：{exp_name}")
        args = build_args(base_args, exp_cfg)
        # 新增
        args.exp_matrix_entry = exp_cfg 
        effective_overrides = {k: v for k, v in exp_cfg.items() if k != "exp_name"}
        print(f"  实验专属配置：{effective_overrides}")
        print("-" * 50)

        _write_status(base_args.save_model_dir, exp_name, "running")
        t0 = time.time()

        try:
            model_path = train(args)
            elapsed    = time.time() - t0

            # ✅ 训练成功后，自动批量推理预设内容图
            if base_args.content_dir:
                output_dir = os.path.join(
                    base_args.save_model_dir, exp_name, "stylized"
                )
                print(f"\n  [推理] 开始批量风格化...")
                batch_stylize(
                    model_path   = model_path,
                    content_dir  = base_args.content_dir,
                    output_dir   = output_dir,
                    use_cbam     = exp_cfg.get("use_cbam",     False),
                    use_cbam_post=exp_cfg.get("use_cbam_post", False),
                    use_convnext = exp_cfg.get("use_convnext", False),
                    use_hf_skip  = exp_cfg.get("use_hf_skip",  False),
                    wt_type       = exp_cfg.get("wt_type",       "db1"),
                    accel        = base_args.accel,
                )

            _write_status(base_args.save_model_dir, exp_name, "done",
                          {"elapsed_s": round(elapsed, 1), "model_path": model_path})
            results.append({
                "exp_name":   exp_name,
                "status":     "✅ 成功",
                "elapsed":    f"{elapsed:.1f}s",
                "model_path": model_path,
            })
            print(f"[{idx}/{total}] ✅ {exp_name} 完成，耗时 {elapsed:.1f}s")

        except Exception as exc:
            elapsed = time.time() - t0
            _write_status(base_args.save_model_dir, exp_name, "failed",
                          {"elapsed_s": round(elapsed, 1), "error": str(exc)})
            results.append({
                "exp_name": exp_name,
                "status":   f"❌ 失败：{exc}",
                "elapsed":  f"{elapsed:.1f}s",
            })
            print(f"[{idx}/{total}] ❌ {exp_name} 失败：{exc}")
            traceback.print_exc()

    # ── 最终汇总 ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  全部实验完成，汇总如下：")
    print(f"{'='*60}")
    for r in results:
        print(f"  {r['exp_name']:<30} {r['status']}  ({r['elapsed']})")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()