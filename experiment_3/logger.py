"""
logger.py

改动说明：
  1. [改造] _save_config 新增 exp_matrix_entry 参数，
             将该实验在 EXPERIMENT_MATRIX 中的完整条目
             写入 config.json 的 "_experiment_config" 字段，
             方便事后对照实验配置
  2. [保留] 其余所有功能不变
"""

import os
import json
import logging
import time
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class ExperimentLogger:
    def __init__(self, args, exp_name: str = None, exp_matrix_entry: dict = None):
        """
        Args:
            args:              训练参数（合并后的完整 args）
            exp_name:          实验名称
            exp_matrix_entry:  该实验在 EXPERIMENT_MATRIX 中的原始条目，
                               用于在 config.json 中单独记录实验专属配置
        """
        timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
        style_name = os.path.splitext(os.path.basename(args.style_image))[0]
        self.exp_name = exp_name or f"exp_{timestamp}_{style_name}"

        # ── 目录 ──────────────────────────────────────────────────
        self.exp_dir   = os.path.join("runs", self.exp_name)
        self.ckpt_dir  = os.path.join(self.exp_dir, "checkpoints")
        self.model_dir = os.path.join(self.exp_dir, "models")
        for d in [self.exp_dir, self.ckpt_dir, self.model_dir]:
            os.makedirs(d, exist_ok=True)

        self._save_config(args, exp_matrix_entry)
        self._init_logger()

        # ── 损失缓冲 ──────────────────────────────────────────────
        self.content_losses: list = []
        self.style_losses:   list = []
        self.tv_losses:      list = []
        self.total_losses:   list = []
        self.log_steps:      list = []
        self.train_start = time.time()

        self.logger.info("=" * 60)
        self.logger.info(f"实验启动：{self.exp_name}")
        self.logger.info(f"目录：{os.path.abspath(self.exp_dir)}")
        self.logger.info("=" * 60)

    def _save_config(self, args, exp_matrix_entry: dict = None):
        config = vars(args).copy()
        config["_saved_at"] = datetime.now().isoformat()

        # ✅ 单独记录该实验在 EXPERIMENT_MATRIX 中的原始条目
        # 方便与其他实验对比时直接看出差异点，不用翻代码
        if exp_matrix_entry is not None:
            config["_experiment_config"] = exp_matrix_entry

        with open(os.path.join(self.exp_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def _init_logger(self):
        self.logger = logging.getLogger(self.exp_name)
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers.clear()
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(os.path.join(self.exp_dir, "train.log"), encoding="utf-8")
        fh.setFormatter(fmt)
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)

    def log_step(self, epoch, step, total_steps,
                 content_loss, style_loss, tv_loss, total_loss, global_step):
        self.content_losses.append(content_loss)
        self.style_losses.append(style_loss)
        self.tv_losses.append(tv_loss)
        self.total_losses.append(total_loss)
        self.log_steps.append(global_step)
        self.logger.info(
            f"Epoch [{epoch}] [{step}/{total_steps}] "
            f"content={content_loss:.4f} style={style_loss:.4f} "
            f"tv={tv_loss:.4f} total={total_loss:.4f}"
        )

    def log_epoch_summary(self, epoch, avg_content, avg_style, avg_tv, avg_total):
        elapsed = time.time() - self.train_start
        self.logger.info("-" * 60)
        self.logger.info(
            f"【Epoch {epoch} 汇总】content={avg_content:.4f} "
            f"style={avg_style:.4f} tv={avg_tv:.4f} "
            f"total={avg_total:.4f} | 耗时={elapsed:.1f}s"
        )
        self.logger.info("-" * 60)

    def get_checkpoint_path(self, epoch, batch_id):
        return os.path.join(self.ckpt_dir, f"ckpt_epoch{epoch}_batch{batch_id}.pth")

    def get_final_model_path(self, epochs, content_weight, style_weight):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(
            self.model_dir,
            f"final_ep{epochs}_{ts}_c{content_weight}_s{style_weight}.model"
        )

    def finalize(self):
        elapsed = time.time() - self.train_start
        self.logger.info(f"训练完成！总耗时：{elapsed:.1f}s ({elapsed/60:.1f} min)")
        self._plot_loss_curve()

    def _plot_loss_curve(self):
        if not self.log_steps:
            return
        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        fig.suptitle(self.exp_name, fontsize=12)
        items = [
            (axes[0], self.content_losses, "Content Loss",  "#2196F3"),
            (axes[1], self.style_losses,   "Style Loss",    "#FF5722"),
            (axes[2], self.tv_losses,      "TV Loss",       "#9C27B0"),
            (axes[3], self.total_losses,   "Total Loss",    "#4CAF50"),
        ]
        for ax, losses, title, color in items:
            ax.plot(self.log_steps, losses, color=color, linewidth=1.5)
            ax.set_title(title)
            ax.set_xlabel("Global Step")
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(self.exp_dir, "loss_curve.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.info(f"损失曲线已保存：{path}")
