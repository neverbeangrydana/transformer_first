from torch.utils.data import Dataset
import os
import shutil
import sys
import traceback

# 避免输出被块缓冲，长时间无新行时像「卡住」
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

import mini_transformer_weng

import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
    f1_score,
    roc_curve,
    ConfusionMatrixDisplay,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# sicDB 十折：fold_1_dod_sicDB.npz … fold_10_dod_sicDB.npz
NPZ_ROOT = r"D:\\Weng\\results"
NPZ_NAME_TEMPLATE = "fold_{fold}_dod_sicDB.npz"
RUN_SINGLE_NPZ_PATH = ""  # 仅跑单折：填入完整路径
SAVE_DIR = r"D:\my_code\processed_data\output transformer sicDB"


class SeqDataset(Dataset):
    def __init__(self, src_list, tgt_list, cov_list):
        self.src_list = src_list
        self.tgt_list = tgt_list
        self.cov_list = cov_list

    def __len__(self):
        return len(self.src_list)

    def __getitem__(self, idx):
        src = torch.tensor(self.src_list[idx], dtype=torch.float32)
        # 保存为 [1]，训练时会 squeeze
        tgt = torch.tensor([self.tgt_list[idx]], dtype=torch.float32)
        cov = torch.tensor(self.cov_list[idx], dtype=torch.float32)
        return src, tgt, cov


def evaluate(model, dataloader_test, criterion, device, start_symbol_id=1):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    all_targets = []
    all_predictions_probs = []

    with torch.no_grad():
        for src, tgt, cov in dataloader_test:
            src = src.to(device)
            tgt = tgt.to(device).float()
            cov = cov.to(device).float()

            src = torch.nan_to_num(src, nan=0.0, posinf=0.0, neginf=0.0)
            cov = torch.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)

            logits, _, _ = model(src, tgt, cov)
            if logits.dim() == 2 and logits.size(1) == 1:
                logits = logits.squeeze(1)

            loss = criterion(logits, tgt.float().squeeze(1))
            total_loss += loss.item() * tgt.numel()
            total_tokens += tgt.numel()

            probs = torch.sigmoid(logits)
            all_predictions_probs.append(probs.detach().cpu())
            all_targets.append(tgt.detach().cpu())

    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
    return avg_loss, all_targets, all_predictions_probs


def plot_roc(y_true, y_prob, save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}", color="blue", lw=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def compute_metrics(y_true, y_prob, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    auc = roc_auc_score(y_true, y_prob)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    return auc, sensitivity, specificity, acc, f1


def bootstrap_metrics(y_true, y_prob, y_pred, n_bootstrap=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    aucs, sens, specs, accs, f1s = [], [], [], [], []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        y_true_sample = y_true[idx]
        y_prob_sample = y_prob[idx]
        y_pred_sample = (y_prob_sample >= 0.5).astype(int) if y_pred is None else y_pred[idx]

        # 兜底：避免采样后只剩单类导致 roc_auc_score 崩掉
        if len(np.unique(y_true_sample)) < 2:
            continue

        try:
            auc, se, sp, acc, f1 = compute_metrics(
                y_true_sample, y_prob_sample, y_pred_sample
            )
        except Exception:
            continue

        aucs.append(auc)
        sens.append(se)
        specs.append(sp)
        accs.append(acc)
        f1s.append(f1)

    def mean_ci(arr):
        arr = np.asarray(arr)
        if arr.size == 0:
            return np.nan, (np.nan, np.nan)
        mean = float(np.mean(arr))
        lower = float(np.percentile(arr, 2.5))
        upper = float(np.percentile(arr, 97.5))
        return mean, (lower, upper)

    return {
        "AUC": mean_ci(aucs),
        "Sensitivity": mean_ci(sens),
        "Specificity": mean_ci(specs),
        "Accuracy": mean_ci(accs),
        "F1-score": mean_ci(f1s),
    }


def fold_metrics_to_row(fold_k, boot_dict):
    row = {"fold": fold_k}
    for name in ("AUC", "Sensitivity", "Specificity", "Accuracy"):
        mean, ci = boot_dict[name]
        row[f"{name}_mean"] = mean
        row[f"{name}_ci95_low"] = ci[0]
        row[f"{name}_ci95_high"] = ci[1]
    return row


def empty_fold_row(fold_k):
    row = {"fold": fold_k}
    for name in ("AUC", "Sensitivity", "Specificity", "Accuracy"):
        row[f"{name}_mean"] = np.nan
        row[f"{name}_ci95_low"] = np.nan
        row[f"{name}_ci95_high"] = np.nan
    return row


_TRANSFORMER_PRES_METRICS = [
    ("AUC (95% CI)", "AUC"),
    ("Sensitivity (95% CI)", "Sensitivity"),
    ("Specificity (95% CI)", "Specificity"),
    ("Accuracy (95% CI)", "Accuracy"),
]


def _transformer_pres_fold_cell(row, prefix):
    m = row[f"{prefix}_mean"]
    lo = row[f"{prefix}_ci95_low"]
    hi = row[f"{prefix}_ci95_high"]
    return f"{m:.3f} (95% CI: {lo:.3f} ~ {hi:.3f})"


def _transformer_pres_mean_only(df, prefix):
    return f"{df[f'{prefix}_mean'].mean():.3f}"


def _transformer_pres_build_table(df):
    df = df.sort_values("fold").reset_index(drop=True)
    by_fold = {int(r["fold"]): r for _, r in df.iterrows()}

    rows = []
    title = "Transformer with time series + covariates (sicDB 10-fold outcome)."
    rows.append([title, "", "", ""])

    blocks = [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
    for a, b, c in blocks:
        rows.append(["", f"Fold{a}", f"Fold{b}", f"Fold{c}"])
        for label, prefix in _TRANSFORMER_PRES_METRICS:
            rows.append(
                [
                    label,
                    _transformer_pres_fold_cell(by_fold[a], prefix),
                    _transformer_pres_fold_cell(by_fold[b], prefix),
                    _transformer_pres_fold_cell(by_fold[c], prefix),
                ]
            )

    rows.append(["", "Fold10", "Mean", ""])
    for label, prefix in _TRANSFORMER_PRES_METRICS:
        rows.append(
            [
                label,
                _transformer_pres_fold_cell(by_fold[10], prefix),
                _transformer_pres_mean_only(df, prefix),
                "",
            ]
        )
    return rows


def write_transformer_10fold_presentation_csv(src_path, out_path=None):
    if out_path is None:
        out_path = os.path.join(
            os.path.dirname(os.path.abspath(src_path)),
            "Transformer_10fold_outcome_metrics_presentation.csv",
        )

    df = pd.read_csv(src_path)
    if "fold" not in df.columns or len(df) < 10:
        print("跳过论文用三列表格：汇总行数不足或非十折。")
        return
    folds = set(int(x) for x in df["fold"].values)
    if folds != set(range(1, 11)):
        print("跳过论文用三列表格：fold 列非 1..10 完整十折。")
        return

    table = _transformer_pres_build_table(df)
    out_df = pd.DataFrame(table)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out_df.to_csv(out_path, index=False, header=False, encoding="utf-8-sig")
    print(f"已写入十折论文用表格：{out_path}")


def run_one_fold(fold_k, npz_path, fold_save_dir, num_epochs=20):
    os.makedirs(fold_save_dir, exist_ok=True)

    print(f"[fold {fold_k}] 正在读取 npz（大文件或网络盘可能需数分钟）…", flush=True)
    dt = np.load(npz_path, allow_pickle=True)
    print(f"[fold {fold_k}] npz 已读入。", flush=True)

    X_ts_train = dt["X_ts_train"]
    X_cov_train = dt["X_cov_train"]
    y_train = dt["y_train"]
    X_ts_test = dt["X_ts_test"]
    X_cov_test = dt["X_cov_test"]
    y_test = dt["y_test"]

    # Transformer 输入形状对齐：swap (N, num_items, T) -> (N, T, num_items)
    X_ts_train_seq = np.transpose(X_ts_train, (0, 2, 1))
    X_ts_train_seq = np.nan_to_num(X_ts_train_seq, nan=0.0, posinf=0.0, neginf=0.0)
    X_ts_test_seq = np.transpose(X_ts_test, (0, 2, 1))
    X_ts_test_seq = np.nan_to_num(X_ts_test_seq, nan=0.0, posinf=0.0, neginf=0.0)

    # covariates：把列值统一转成 list[list]，交给 Dataset 再 tensor 化
    X_cov_train_df = pd.DataFrame(X_cov_train)
    X_cov_train_df = X_cov_train_df.replace({"M": 0, "F": 1, "男": 0, "女": 1})
    covariates_list = X_cov_train_df.values.tolist()

    X_cov_test_df = pd.DataFrame(X_cov_test)
    X_cov_test_df = X_cov_test_df.replace({"M": 0, "F": 1, "男": 0, "女": 1})
    covariates_list_test = X_cov_test_df.values.tolist()

    _cov_dim_expected = int(getattr(mini_transformer_weng, "covariate_dim", 2))
    _n_cov_tr = int(X_cov_train_df.shape[1])
    _n_cov_te = int(X_cov_test_df.shape[1])
    if _n_cov_tr != _cov_dim_expected or _n_cov_te != _cov_dim_expected:
        raise ValueError(
            f"协变量列数 ({_n_cov_tr} train / {_n_cov_te} test) 与 "
            f"mini_transformer_weng.covariate_dim={_cov_dim_expected} 不一致，"
            f"请改 npz 特征列或改模型 cov_proj 输入维。"
        )

    print(
        f"[fold {fold_k}] 数据: train {X_ts_train.shape}, test {X_ts_test.shape}, "
        f"cov列={_n_cov_tr}, y_train={len(y_train)}",
        flush=True,
    )

    train_y_t = torch.tensor(y_train, dtype=torch.float32)
    train_num_pos = int((train_y_t == 1).sum().item())
    train_num_neg = int((train_y_t == 0).sum().item())
    train_num_pos = max(train_num_pos, 1)
    train_num_neg = max(train_num_neg, 1)
    pos_weight_val = train_num_neg / train_num_pos
    pos_weight_val = float(min(pos_weight_val, 50.0))

    dataset = SeqDataset(X_ts_train_seq, y_train, covariates_list)
    _bs = 32
    # drop_last=True 且样本数 < batch_size 时无训练 batch，看起来像「卡住」
    _drop_last_train = len(dataset) >= _bs * 2
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=_bs,
        shuffle=True,
        drop_last=_drop_last_train,
    )
    _n_batch_tr = len(dataloader)
    print(
        f"[fold {fold_k}] DataLoader: len={len(dataset)}, batches/epoch={_n_batch_tr}, "
        f"drop_last={_drop_last_train}, device={device}",
        flush=True,
    )
    if _n_batch_tr == 0:
        raise RuntimeError(
            f"训练集 batch 数为 0（样本数 {len(dataset)} < batch_size {_bs}）。"
            f"请减小 batch_size 或增加样本。"
        )

    print(
        f"[fold {fold_k}] 初始化模型并加载到 {device}（CUDA 首次可能较慢）…",
        flush=True,
    )
    model = mini_transformer_weng.Transformer(tgt_vocab=3, d_model=30, N=6, heads=15).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_val, device=device))
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    grad_clip_norm = 1.0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        _log_every = max(1, _n_batch_tr // 10)

        print(
            f"[fold {fold_k}] 开始 epoch {epoch + 1}/{num_epochs}，"
            f"每 ~{_log_every} 个 batch 打印一次 loss",
            flush=True,
        )

        for src, tgt, cov in dataloader:
            src = src.to(device)
            tgt = tgt.to(device).float()
            cov = cov.to(device).float()

            src = torch.nan_to_num(src, nan=0.0, posinf=0.0, neginf=0.0)
            cov = torch.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)

            optimizer.zero_grad()

            logits, _, _ = model(src, tgt, cov)
            if logits.dim() == 2 and logits.size(1) == 1:
                logits = logits.squeeze(1)
            tgt_flat = tgt.float().squeeze(1)

            logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)

            loss = criterion(logits, tgt_flat)
            if torch.isnan(loss):
                raise RuntimeError(
                    f"nan loss at fold={fold_k}, epoch={epoch}, batch={batch_count}"
                )

            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1
            if batch_count == 1 or batch_count % _log_every == 0:
                print(
                    f"[fold {fold_k}]   batch {batch_count}/{_n_batch_tr}  "
                    f"loss={loss.item():.4f}",
                    flush=True,
                )

        avg_loss = total_loss / batch_count if batch_count else float("nan")
        print(
            f"[fold {fold_k}] Epoch [{epoch+1}/{num_epochs}] Average Loss: {avg_loss:.4f}",
            flush=True,
        )

    torch.save(model.state_dict(), os.path.join(fold_save_dir, "model_weights.pth"))

    dataset_test = SeqDataset(X_ts_test_seq, y_test, covariates_list_test)
    _drop_last_te = len(dataset_test) >= _bs * 2
    dataloader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=_bs,
        shuffle=False,
        drop_last=_drop_last_te,
    )
    if len(dataloader_test) == 0:
        print(
            f"[fold {fold_k}] 测试集无 batch（len={len(dataset_test)}），跳过评估。",
            flush=True,
        )
        return None

    print(f"[fold {fold_k}] 评估中…", flush=True)
    _, labels, probs = evaluate(model, dataloader_test, criterion, device, start_symbol_id=1)

    y_true = torch.cat(labels).reshape(-1).numpy().astype(int)
    y_probs = torch.cat(probs).reshape(-1).numpy()

    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        print(f"[fold {fold_k}] 有效评估样本不足或仅单一类别，跳过 Bootstrap。")
        return None

    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    youden_index = tpr - fpr
    best_threshold = thresholds[np.argmax(youden_index)]

    y_pred = (y_probs >= best_threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(fold_save_dir, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plot_roc(y_true, y_probs, save_path=os.path.join(fold_save_dir, "roc_curve.png"))

    results = bootstrap_metrics(y_true, y_probs, y_pred, n_bootstrap=2000, seed=42)
    for name, (mean, ci) in results.items():
        print(f"[fold {fold_k}] {name}: {mean:.3f} (95% CI: {ci[0]:.3f} ~ {ci[1]:.3f})")

    return fold_metrics_to_row(fold_k, results)


if RUN_SINGLE_NPZ_PATH.strip():
    _npz_jobs = [(1, RUN_SINGLE_NPZ_PATH.strip())]
else:
    _npz_jobs = [
        (k, os.path.join(NPZ_ROOT, NPZ_NAME_TEMPLATE.format(fold=k)))
        for k in range(1, 11)
    ]

_summary_rows = []
_summary_csv_path = os.path.join(SAVE_DIR, "Transformer_10fold_outcome_metrics.csv")
NUM_EPOCHS = 1


def _flush_transformer_summary_csv():
    if not _summary_rows:
        return
    os.makedirs(SAVE_DIR, exist_ok=True)
    pd.DataFrame(_summary_rows).to_csv(
        _summary_csv_path, index=False, encoding="utf-8-sig"
    )
    print(f"已更新汇总 CSV：{_summary_csv_path}（当前 {len(_summary_rows)} 折）")


for _fold_k, _npz_path in _npz_jobs:
    try:
        _fold_save_dir = (
            SAVE_DIR
            if RUN_SINGLE_NPZ_PATH.strip()
            else os.path.join(SAVE_DIR, f"fold_{_fold_k}")
        )
        os.makedirs(_fold_save_dir, exist_ok=True)

        if not os.path.isfile(_npz_path):
            print(f"跳过 fold {_fold_k}：文件不存在 {_npz_path}")
            if not RUN_SINGLE_NPZ_PATH.strip():
                _summary_rows.append(empty_fold_row(_fold_k))
                _flush_transformer_summary_csv()
            continue

        print(f"\n========== fold {_fold_k} | {_npz_path} ==========\n")

        row = run_one_fold(_fold_k, _npz_path, _fold_save_dir, num_epochs=NUM_EPOCHS)
        if row is None:
            _summary_rows.append(empty_fold_row(_fold_k))
        else:
            _summary_rows.append(row)

        _flush_transformer_summary_csv()

    except Exception as _fold_exc:
        traceback.print_exc()
        print(f"fold {_fold_k} 运行失败：{_fold_exc}")
        if not RUN_SINGLE_NPZ_PATH.strip():
            _summary_rows.append(empty_fold_row(_fold_k))
        _flush_transformer_summary_csv()


if _summary_rows:
    _flush_transformer_summary_csv()
    print(f"\n十折汇总已完成：{_summary_csv_path}")

    if not RUN_SINGLE_NPZ_PATH.strip():
        pres_csv_default = os.path.join(
            SAVE_DIR, "Transformer_10fold_outcome_metrics_presentation.csv"
        )
        write_transformer_10fold_presentation_csv(
            _summary_csv_path, out_path=pres_csv_default
        )

        # 兼容你说的“presentation.csv”命名
        pres_csv_short = os.path.join(SAVE_DIR, "presentation.csv")
        if os.path.isfile(pres_csv_default):
            shutil.copyfile(pres_csv_default, pres_csv_short)
            print(f"已拷贝到：{pres_csv_short}")
else:
    print("警告：无任何折结果。")

