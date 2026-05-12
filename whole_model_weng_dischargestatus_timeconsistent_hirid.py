from torch.utils.data import Dataset
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import mini_transformer_weng
import ast
import os
import sys
import numpy as np

# 须在 import pyplot 之前：全程无图形窗口；可用环境变量 HIRID_MPLBACKEND 指定后端（默认 Agg）
import matplotlib

matplotlib.use(os.environ.get("HIRID_MPLBACKEND", "Agg"), force=True)
import matplotlib.pyplot as plt

import shap

loss_list = []

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    title = "Transformer with time series + covariates (HiRID 10-fold outcome)."
    rows.append([title, "", "", ""])

    blocks = [
        (1, 2, 3),
        (4, 5, 6),
        (7, 8, 9),
    ]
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
        print("跳过论文用三列表格：fold 列非 1…10 完整十折。")
        return
    table = _transformer_pres_build_table(df)
    out_df = pd.DataFrame(table)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out_df.to_csv(out_path, index=False, header=False, encoding="utf-8-sig")
    print(f"已写入十折论文用表格：{out_path}")


if __name__ == "__main__" and not globals().get("_FOLD_CHILD_RUN", False):
    npz_root = r"D:\Weng\hirid\hirid-a-high-time-resolution-icu-dataset-1.1.1\hirid-a-high-time-resolution-icu-dataset-1.1.1"
    npz_template = "fold_{fold}_discharge_status_ts.npz"
    summary_csv_path = os.path.join(npz_root, "Transformer_10fold_outcome_metrics.csv")
    summary_rows = []

    for fold_k in range(1, 11):
        npz_path = os.path.join(npz_root, npz_template.format(fold=fold_k))
        if not os.path.isfile(npz_path):
            print(f"跳过 fold {fold_k}：文件不存在 {npz_path}")
            summary_rows.append(empty_fold_row(fold_k))
            pd.DataFrame(summary_rows).to_csv(
                summary_csv_path, index=False, encoding="utf-8-sig"
            )
            continue

        print(f"\n========== fold {fold_k} | {npz_path} ==========\n")
        child_globals = {
            "__name__": "__main__",
            "_FOLD_CHILD_RUN": True,
            "_CURRENT_FOLD_K": fold_k,
            "_CURRENT_FOLD_NPZ_PATH": npz_path,
            "_SUMMARY_CSV_PATH": summary_csv_path,
            "_SUMMARY_ROWS": summary_rows,
        }
        with open(__file__, "r", encoding="utf-8") as f:
            code = f.read()
        exec(compile(code, __file__, "exec"), child_globals)
        summary_rows = child_globals.get("_SUMMARY_ROWS", summary_rows)

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(
            summary_csv_path, index=False, encoding="utf-8-sig"
        )
        print(f"\n十折汇总已完成：{summary_csv_path}")
        write_transformer_10fold_presentation_csv(summary_csv_path)
    else:
        print("警告：无任何折结果，未生成 Transformer_10fold_outcome_metrics.csv")
    sys.exit(0)


class SeqDataset(Dataset):
    def __init__(self, src_list, tgt_list, cov_list):
        self.src_list = src_list
        self.tgt_list = tgt_list
        self.cov_list = cov_list

    def __len__(self):
        return len(self.src_list)

    def __getitem__(self, idx):
        src = torch.tensor(self.src_list[idx], dtype=torch.float32)
        tgt = torch.tensor([self.tgt_list[idx]], dtype=torch.float32)
        cov = torch.tensor(self.cov_list[idx], dtype=torch.float32)
        return src, tgt, cov


from torch.utils.data import DataLoader
import numpy as np


# ----------------------------------------------------------
# 1. 加载 npz
# ----------------------------------------------------------
data = np.load(
    globals().get(
        "_CURRENT_FOLD_NPZ_PATH",
        r"D:\Weng\hirid\hirid-a-high-time-resolution-icu-dataset-1.1.1\hirid-a-high-time-resolution-icu-dataset-1.1.1\fold_4_discharge_status_ts.npz",
    ),
    allow_pickle=True
)

N=len(data["X_ts_train"])
# ----------------------------------------------------------
# 2. 取出内容
# ----------------------------------------------------------
X_ts_train  = data["X_ts_train"][:N]      # shape (N_train, num_items, T)
X_cov_train = data["X_cov_train"][:N]    # shape (N_train, C)
y_train     = data["y_train"][:N]         # shape (N_train,)

X_ts_test  = data["X_ts_test"][:N]
X_cov_test = data["X_cov_test"][:N]
y_test     = data["y_test"][:N]

cov_columns = data["cov_columns"][:N]     # 协变量列名 list

print("X_ts_train shape:", X_ts_train.shape)
print("X_cov_train shape:", X_cov_train.shape)
print("y_train shape:", y_train.shape)


src_samples = X_ts_train  # 100 samples, 15 tokens each

#src_samples = pd.DataFrame(src_samples)

print("OK")

#print((src_samples[2000]))


import ast
import numpy as np

# 假设 src_samples 是 pandas 的 Series，每个元素是字符串形式的二维列表
#src_samples = src_samples.apply(lambda x: x.T)
src_samples = src_samples.transpose(0, 2, 1)

src_samples = np.nan_to_num(src_samples, nan=0.0, posinf=0.0, neginf=0.0)


tgt_samples = y_train

#tgt_samples = pd.DataFrame(tgt_samples)

# tgt_samples = dataset["allcause_death_time_binary"]

selected_columns = ["age", "sex"]

train_labels = torch.tensor(tgt_samples)
class_counts = torch.bincount(train_labels)
print(class_counts)

df_selected = X_cov_train

df_selected = pd.DataFrame(df_selected)

#df_selected = df_selected.replace({"M": 0, "F": 1})

# 转为列表：每一行是一个 list，共 N 行
covariates_list = df_selected.values.tolist()

# print(covariates_list)

src_samples_test = X_ts_test

#src_samples_test = pd.DataFrame(src_samples_test)

#src_samples_test = src_samples_test.apply(lambda x: x.T)
src_samples_test = src_samples_test.transpose(0, 2, 1)

src_samples_test = np.nan_to_num(src_samples_test, nan=0.0, posinf=0.0, neginf=0.0)



tgt_samples_test = y_test

#tgt_samples_test = pd.DataFrame(tgt_samples_test)

# tgt_samples_test = dataset_test["allcause_death_time_binary"]

selected_columns_test = ["age", "sex"]

df_selected_test = X_cov_test

df_selected_test = pd.DataFrame(df_selected_test)

#df_selected_test = df_selected_test.replace({"M": 0, "F": 1})

# 转为列表：每一行是一个 list，共 N 行
covariates_list_test = df_selected_test.values.tolist()

import torch
from collections import Counter

import torch

# 假设你有一个 LongTensor：[0, 0, 1, 1, 1, 0, 0, 0, 1]
train_labels = torch.tensor(tgt_samples)
class_counts = torch.bincount(train_labels)
total = class_counts.sum().item()

# 计算反比权重
class_weights = total / (len(class_counts) * class_counts)

from collections import Counter
import torch

# 1. 将标签转成 tensor（确保是 0/1）
labels = torch.tensor(tgt_samples_test, dtype=torch.float32)

# 2. 统计正负样本数量
num_pos = (labels == 1).sum().item()
num_neg = (labels == 0).sum().item()

# 3. 计算正类的权重（pos_weight）
#    通常设为负样本数 / 正样本数，使得正类惩罚更重
pos_weight_val = num_neg / num_pos
# pos_weight_val = 1

# 4. 创建损失函数


# 构建 Dataset 和 DataLoader
dataset = SeqDataset(src_samples, tgt_samples, covariates_list)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, drop_last=True)

num_epochs = 1

#model = mini_transformer_weng.Transformer(tgt_vocab=3, d_model=30, N=6, heads=6)


def generate_square_subsequent_mask(sz):
    """
    生成下三角掩码，用于 Transformer 解码器中的 tgt_mask。
    sz: tgt 序列长度
    返回: [sz, sz] 的掩码矩阵
    """
    mask = torch.triu(torch.ones(sz, sz), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf'))  # 上三角设置为 -inf
    return mask  # 下三角为 0（可见），上三角为 -inf（不可见）


model = mini_transformer_weng.Transformer(tgt_vocab=3, d_model=30, N=6, heads=15).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_val, device=device))
optimizer = optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(num_epochs):
    model.train()
    total_loss = 0.0
    batch_count = 0

    for batch_idx, (src, tgt, cov) in enumerate(dataloader):
        src = src.to(device)          # [B, ..., ...]
        tgt = tgt.to(device).float()  # [B]
        cov = cov.to(device).float()  # [B, num_cov]

        optimizer.zero_grad()

        logits, cls_vectors, attn_maps = model(src, tgt, cov)  # 假设 logits: [B] or [B,1]

        if logits.dim() == 2 and logits.size(1) == 1:
            logits = logits.squeeze(1)

        tgt = tgt.float().squeeze(1)

        loss = criterion(logits, tgt)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batch_count += 1
        loss_list.append(loss.item())

        if batch_idx % 1 == 0:
            print(f"Epoch {epoch} Batch {batch_idx} Loss {loss.item():.4f}")

    avg_loss = total_loss / batch_count
    print(f"Epoch [{epoch+1}/{num_epochs}] Average Loss: {avg_loss:.4f}")


    # 训练结束后绘制 loss 曲线
    plt.figure(figsize=(10, 5))
    plt.plot(loss_list, label="Batch Loss")
    plt.xlabel("Batch")
    plt.ylabel("Loss")
    plt.title("Training Loss Trajectory")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.close()


dataset_test = SeqDataset(src_samples_test, tgt_samples_test, covariates_list)
dataloader_test = DataLoader(dataset_test, batch_size=32, shuffle=True, drop_last=True)


def generate_square_subsequent_mask(sz):
    return torch.triu(torch.ones(sz, sz) * float('-inf'), diagonal=1)


def evaluate(model, dataloader_test, criterion, device, start_symbol_id):
    '''model.eval()
    total_loss = 0
    total_tokens = 0
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for src, tgt,cov in dataloader_test:
            src = src.to(device)         # [seq_len, batch_size]
            tgt = tgt.to(device)

            tgt_input = tgt
            tgt_output = tgt

            src = src.unsqueeze(1)
            tgt_input = tgt_input.unsqueeze(1)
            tgt_output = tgt_output.unsqueeze(1)
            # 推理
            clean_cov = [[x.item() if isinstance(x, torch.Tensor) else x for x in row] for row in cov]
            covariates = torch.tensor(clean_cov, dtype=torch.float32)
            covariates = covariates.transpose(0, 1)

            output, cls_vectors = model(src, tgt_input,covariates)  # shape: [tgt_len-1, batch_size, vocab_size]
            loss = criterion(output.reshape(-1, output.shape[-1]), tgt_output.reshape(-1))
            total_loss += loss.item() * tgt_output.numel()
            total_tokens += tgt_output.numel()

            # 保存预测和标签（可选）
            predicted_tokens = output.argmax(dim=-1)  # [tgt_len-1, batch_size]
            all_predictions.append(predicted_tokens.cpu())
            all_targets.append(tgt_output.cpu())

            from sklearn.manifold import TSNE
            import matplotlib.pyplot as plt

            tsne = TSNE(n_components=2, random_state=42)
            reduced = tsne.fit_transform(cls_vectors)

            plt.figure(figsize=(8, 6))
            plt.scatter(reduced[:, 0], reduced[:, 1], c=tgt, cmap='tab10', alpha=0.7)
            plt.colorbar()
            plt.title("t-SNE Visualization of Transformer Encoder Representations")
            plt.close()

    avg_loss = total_loss / total_tokens
    print(f"Validation Loss: {avg_loss:.4f}")

    return avg_loss, all_predictions, all_targets'''
    model.eval()
    total_loss = 0
    total_tokens = 0
    all_predictions = []
    all_predictions_probs = []
    all_targets = []

    import torch

    with torch.no_grad():
        shap_values_token_all = []
        for src, tgt, cov in dataloader_test:
            # 与训练 DataLoader 一致：已是 float tensor，直接搬到 device（避免 torch.tensor(tensor) 警告与多余整型转换）
            src = src.to(device).float()
            tgt = tgt.to(device).float()
            cov = cov.to(device).float()

            '''import torch

            batch_size = tgt.size(0)
            length = 78

            # 创建一个全零的基础张量，形状 [batch_size, length]
            expanded = torch.zeros((batch_size, length), dtype=tgt.dtype, device=tgt.device)

            # 找到 tgt==1 的索引，填充1
            ones_idx = (tgt == 1).nonzero(as_tuple=True)[0]
            expanded[ones_idx] = 1

            tgt = expanded

            #print(tgt)

            batch_size = src.size(0)
            max_len = 78

            #src = src.unsqueeze(1)  # [B, 1, L]'''
            # 构造 covariates
            clean_cov = [[x.item() if isinstance(x, torch.Tensor) else x for x in row] for row in cov]
            covariates = torch.tensor(clean_cov, dtype=torch.float32).to(device)

            covariates = torch.nan_to_num(covariates, nan=0.0)

            '''mask = (src != 2).int()
            # 编码器输出
            memory = model.encode(src, covariates)

            # 自回归解码
            ys = torch.zeros((batch_size, 1), dtype=torch.long).fill_(start_symbol_id).to(device)  # 初始为 <s> token

            for _ in range(max_len - 1):
                tgt_mask = torch.triu(
                    torch.full((ys.size(1), ys.size(1)), float('-inf'), device=device), diagonal=1
                )
                #out = model.decode(ys, memory, tgt_mask=tgt_mask)
                #logits = model.out(out[:, -1:, :])  # 只取最后一个时间步
                out = model.decode(ys, memory)  # [B, T, 512]
                #print("ys shape:", ys.shape)  # 应该是 [B, T]
                #print("decoder output shape:", out.shape)  # 应该是 [B, T, 512]
                #print("out[:, -1, :].shape:", out[:, -1, :].shape)  # 应该是 [B, 512]
                logits = model.out(out[:, -1, :])  # [B, 512] → Linear → [B, vocab_size]
                #print(logits)
                next_token = logits.argmax(dim=-1)  # [B, 1]
                next_token = next_token.unsqueeze(1)
                ys = torch.cat([ys, next_token], dim=1)
                #ys = next_token

            #loop end

            output = model.out(model.decode(ys, memory))  # 再次生成 logits 计算 loss
            #print(output[0])  # 输出一个样本的预测向量
            print(torch.softmax(output[0], dim=-1))  # 输出 softmax 后的概率分布'''

            # print(tgt.shape)
            # if tgt.dim() == 1:
            # tgt = tgt.unsqueeze(1)  # Ensure tgt is [B, T]
            # 例如输出: torch.Size([32]) ← 一维张量
            # tgt_output = tgt[:, :ys.size(1)].to(device)

            # print("output.shape:", output.shape)  # 应该是 [B, T, V]
            # print("tgt_output.shape:", tgt_output.shape)  # 应该是 [B, T]

            # positive_logits = output[:, 1]  # shape [B]
            # loss = criterion(positive_logits, tgt_output.float())

            # output: [B, T, 1] → squeeze 最后一维变为 [B, T]

            '''positive_logits = output.squeeze(-1)

            # tgt_output: 目标标签，必须是 float 类型，形状 [B, T]
            tgt_output = tgt[:, :positive_logits.size(1)].float().to(device)

            loss = criterion(positive_logits, tgt_output)'''

            logits, _, _ = model(src, tgt, covariates)  # [batch_size]
            probs = torch.sigmoid(logits)  # 转换为概率 [0, 1]
            # probs = logits  # 转换为概率 [0, 1]
            # preds = (probs > 0.5).long()  # 二值化预测

            tgt1 = tgt.float().to(device)

            # src_transposed = src.transpose(1, 2)

            # import numpy as np
            #
            # # 生成一个 38x78 的随机矩阵，每个值在 0 到 1 之间
            # #random_matrix = np.random.rand(1, 38, 78)
            #
            # #background_texts = random_matrix
            #
            # def wrapped_model(inputs):
            #     # 假设 inputs 是一个拼接后的 numpy 数组
            #     # 需要将它还原为 src, tgt, covariates
            #     inputs = torch.tensor(inputs, dtype=torch.float32)
            #
            #     # 根据实际维度划分，比如：
            #     # src: [:, :38*78], tgt: [:, 38], covariates: [:, -10]
            #     src = inputs[:, :2964].reshape(-1, 78, 38)
            #     tgt = inputs[:, 2964:2964 + 78]
            #     covariates = inputs[:, -10:]
            #
            #     with torch.no_grad():
            #         output = model(src, tgt, covariates)
            #         if isinstance(output, tuple):
            #             output = output[0]
            #         if not isinstance(output, torch.Tensor):
            #             raise ValueError(f"Unexpected output type: {type(output)}")
            #         return np.array(output.detach().cpu())  # 保证100%是 numpy.ndarray
            #
            # # 假设 src: [N, 38, 78], tgt: [N, 38], covariates: [N, 10]
            # #src_flat = src.reshape(src.shape[0], -1)  # [N, 2964]
            # #src_flat = src.reshape(src.shape[0], -1)
            #
            # # 保证维度一致
            # if tgt.dim() == 1:
            #     tgt = tgt.unsqueeze(1)
            # if covariates.dim() == 1:
            #     covariates = covariates.unsqueeze(1)
            #
            # #background_inputs = torch.cat([src_flat, tgt, covariates], dim=1)
            # src1 = src  # 转为 NumPy array
            #
            # src1 = src1[0]
            #
            # src_flat = src1.reshape(1, -1)  # [1, 2964]
            #
            # # 设置生成样本的数量
            # num_samples = 10
            #
            # # 添加高斯噪声，制造“不同”的样本
            # src_noisy = src_flat + 0.01 * torch.randn((num_samples, src_flat.shape[1])).to(src.device)
            # cov_noisy = covariates + 0.01 * torch.randn((num_samples, covariates.shape[1])).to(covariates.device)
            #
            # # 拼接
            # background_inputs = torch.cat([src_noisy, cov_noisy], dim=1)  # shape: [10, 2964 + 10]
            #
            # print("background_inputs shape:", background_inputs.shape)
            #
            #
            # #background_inputs = torch.cat([src_flat, covariates], dim=1)  # [N, 2964+38+10]
            #
            # #print("background_inputs shape:", background_inputs.shape)
            #
            # background_inputs = background_inputs.cpu().numpy()
            #
            #
            # explainer = shap.KernelExplainer(wrapped_model, background_inputs)
            #
            # #explainer = shap.KernelExplainer(model, background_texts)
            #
            #
            #
            # if isinstance(src_flat, np.ndarray):
            #     src_flat = torch.tensor(src_flat, dtype=torch.float32)
            #     print("src_flat shape:", src_flat.shape)
            #
            # if isinstance(covariates, np.ndarray):
            #     covariates = torch.tensor(covariates, dtype=torch.float32)
            #
            # src_input = torch.cat([src_flat, covariates], dim=1)  # [1, 2975]
            #
            # src_input = src_input.detach().cpu().numpy()
            #
            # print("src_input")
            # print(src_input)
            #
            # shap_values = explainer.shap_values(src_input,nsamples=100)
            #
            # print("shap_values")
            # print(shap_values)
            #
            # import numpy as np
            #
            # shap_values_array = shap_values  # shape (1, 2974)
            # shap_values_flat = shap_values_array[0]  # shape (2974,)
            #
            # # 前2964是token特征
            # token_shap_values = shap_values_flat[:78 * 38].reshape(78, 38)  # (78, 38)
            #
            # # 对每个token的38个特征求绝对值和
            # shap_values_per_token = np.sum(np.abs(token_shap_values), axis=1)  # (78,)
            #
            #
            # # 剩余10个是covariates，你可以单独处理：
            # covariate_shap_values = shap_values_flat[78 * 38:]  # (10,)
            #
            # print(shap_values.shape)
            #
            # #shap_values_positive =shap_values[0][0]
            #
            # #print("shap_values_positive shape:", shap_values_positive.shape)
            #
            # #shap_values_per_token = np.sum(np.abs(shap_values_positive), axis=0)
            #
            # #my_list = [list(range(1, 39)) for _ in range(32)]
            # #my_list = list(range(1, 79))
            # my_list = list(range(1, 79))
            # str_list = [str(x) for x in my_list]
            #
            # #print(my_list)
            #
            # tokens = str_list
            #
            #
            #
            # shap_values_per_token = (shap_values_per_token-shap_values_per_token.min()) / (shap_values_per_token.max()-shap_values_per_token.min()+1e-8)
            #
            #
            # shap_values_token_all.append(shap_values_per_token)
            #
            # '''
            #
            # import matplotlib.pyplot as plt
            #
            # #plt.figure(figsize=(12,2))
            # plt.figure(figsize=(len(tokens) * 0.6, 2))  # 适当扩大画布宽度
            #
            #
            # plt.title("SHAP")
            #
            # import matplotlib.pyplot as plt
            # import matplotlib.cm as cm
            #
            # print("Ok")
            # print(tokens)
            # print(len(shap_values_per_token))
            # print(len(tokens))
            #
            #
            #
            # for i,(token,shap_val) in enumerate(zip(tokens,shap_values_per_token)):
            #     print(shap_val)
            #     #color = cm.Reds(shap_val)
            #     cmap = plt.get_cmap('cool')
            #
            #     color = cmap(shap_val)  # 1和2使用colormap颜色
            #
            #     plt.text(i * 0.02, 0, token, color=color, fontsize=12, ha='center')
            #
            # plt.axis("off")
            # plt.show()
            #
            # print("重要token:",[token for token,shap_val in zip(tokens,shap_values_per_token) if shap_val>0.3])
            #
            # '''
            #
            # tgt = tgt.squeeze(1)

            #loss = criterion(logits, tgt.float())

            loss = criterion(logits, tgt.float().squeeze(1))

            # loss = criterion(output.reshape(-1, output.shape[-1]), tgt_output.reshape(-1))
            total_loss += loss.item() * tgt.numel()
            total_tokens += tgt.numel()
            # print(ys)
            # all_predictions.append(ys)
            all_predictions_probs.append(probs)
            # all_predictions.append(preds)
            all_targets.append(tgt.cpu())

            # 可视化
            # cls_vectors = memory.mean(dim=1).detach().cpu().numpy()
            '''from sklearn.manifold import TSNE
            import matplotlib.pyplot as plt

            tsne = TSNE(n_components=2, random_state=42)
            reduced = tsne.fit_transform(cls_vectors)

            plt.figure(figsize=(8, 6))
            plt.scatter(reduced[:, 0], reduced[:, 1], c=tgt.cpu(), cmap='tab10', alpha=0.7)
            plt.colorbar()
            plt.title("t-SNE Visualization of Transformer Encoder Representations")
            plt.close()'''

    # import numpy as np
    # import matplotlib.pyplot as plt
    #
    # # 假设 shap_values_token_all 是一个二维列表或数组，形状为 [N, token_num]
    # shap_values_matrix = np.array(shap_values_token_all)
    # group_size = 32
    # num_samples, token_num = shap_values_matrix.shape
    #
    # # 计算完整分组的数量（丢弃不足32的最后一组）
    # num_groups = num_samples // group_size
    #
    # # 初始化累加矩阵
    # cumulative_shap = np.zeros((group_size, token_num))
    #
    # # 分组累加（丢弃最后不足32的样本）
    # for i in range(num_groups):
    #     start = i * group_size
    #     end = start + group_size
    #     group = shap_values_matrix[start:end]  # shape: [32, token_num]
    #     #cumulative_shap += group
    #     cumulative_shap += group / num_groups
    #
    # # 可视化最终累加热图
    # plt.figure(figsize=(12, 8))
    # plt.imshow(cumulative_shap, cmap='coolwarm', aspect='auto')
    # plt.colorbar(label='Accumulated SHAP value')
    #
    # plt.xlabel('Token Index')
    # plt.ylabel('Sample Index (1-32)')
    # plt.title('Accumulated SHAP Values Heatmap (Grouped by 32 samples)')
    #
    # plt.yticks(ticks=np.arange(group_size), labels=np.arange(1, group_size + 1))
    # plt.show()

    avg_loss = total_loss / total_tokens
    print(f"Validation Loss: {avg_loss:.4f}")
    return avg_loss, all_targets, all_predictions_probs


# test_loss, preds, labels = evaluate(model, dataloader_test, criterion, device)
test_loss, labels, probs = evaluate(model, dataloader_test, criterion, device, start_symbol_id=1)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np

# 假设 preds 是 shape: [seq_len, batch]，你可以将它展平
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, precision_score,
    recall_score, accuracy_score, f1_score, roc_curve
)

y_true = torch.cat(labels).reshape(-1).numpy()
y_probs = torch.cat(probs).reshape(-1).numpy()

fpr, tpr, thresholds = roc_curve(y_true, y_probs)

# 找到最佳阈值
youden_index = tpr - fpr
best_threshold = thresholds[np.argmax(youden_index)]
print(f"Best threshold = {best_threshold:.3f}")

y_pred = (y_probs >= best_threshold).astype(int)

# y_pred = torch.cat(preds, dim=0).reshape(-1).numpy
# preds = [np.atleast_1d(p) for p in preds]

# y_pred = np.concatenate(preds, axis=0).reshape(-1)

# threshold = 0.469
# y_pred = (y_probs >= threshold).astype(int)

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.close()

# 计算预测指标，AUC等

'''import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_score, recall_score
from sklearn.utils import resample

def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    auc = roc_auc_score(y_true, y_prob)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # Recall for class 1
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # Recall for class 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value

    return auc, sensitivity, specificity, ppv, npv

def bootstrap_metrics(y_true, y_prob, n_bootstrap=2000, threshold=0.5, seed=42):
    np.random.seed(seed)
    aucs, sens, specs, ppvs, npvs = [], [], [], [], []

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    for _ in range(n_bootstrap):
        indices = np.random.choice(len(y_true), size=len(y_true), replace=True)
        y_true_sample = y_true[indices]
        y_prob_sample = y_prob[indices]

        try:
            auc, se, sp, ppv, npv = compute_metrics(y_true_sample, y_prob_sample, threshold)
            aucs.append(auc)
            sens.append(se)
            specs.append(sp)
            ppvs.append(ppv)
            npvs.append(npv)
        except:
            continue  # skip in case of rare invalid confusion matrix

    def mean_ci(arr):
        arr = np.array(arr)
        mean = np.mean(arr)
        lower = np.percentile(arr, 2.5)
        upper = np.percentile(arr, 97.5)
        return mean, (lower, upper)

    return {
        'AUC': mean_ci(aucs),
        'Sensitivity': mean_ci(sens),
        'Specificity': mean_ci(specs),
        'PPV': mean_ci(ppvs),
        'NPV': mean_ci(npvs)
    }

# 示例数据

results = bootstrap_metrics(y_true, y_probs, n_bootstrap=2000, threshold=0.5)

# 打印结果
for name, (mean, ci) in results.items():
    print(f"{name}: {mean:.3f} (95% CI: {ci[0]:.3f} ~ {ci[1]:.3f})")'''

import numpy as np
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, precision_score,
    recall_score, accuracy_score, f1_score, roc_curve
)


def plot_roc(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}", color='blue', lw=2)
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.close()


def compute_metrics(y_true, y_prob, y_pred):
    # y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    auc = roc_auc_score(y_true, y_prob)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # Recall for class 1
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # Recall for class 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    return auc, sensitivity, specificity, ppv, npv, acc, f1


def bootstrap_metrics(y_true, y_prob, y_pred, n_bootstrap=2000, seed=42):
    np.random.seed(seed)
    aucs, sens, specs, ppvs, npvs, accs, f1s = [], [], [], [], [], [], []

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    for _ in range(n_bootstrap):
        indices = np.random.choice(len(y_true), size=len(y_true), replace=True)
        y_true_sample = y_true[indices]
        y_prob_sample = y_prob[indices]
        y_pred_sample = y_pred[indices]

        try:
            auc, se, sp, ppv, npv, acc, f1 = compute_metrics(y_true_sample, y_prob_sample, y_pred_sample)
            aucs.append(auc)
            sens.append(se)
            specs.append(sp)
            ppvs.append(ppv)
            npvs.append(npv)
            accs.append(acc)
            f1s.append(f1)
        except:
            continue  # skip in case of rare invalid confusion matrix

    def mean_ci(arr):
        arr = np.array(arr)
        mean = np.mean(arr)
        lower = np.percentile(arr, 2.5)
        upper = np.percentile(arr, 97.5)
        return mean, (lower, upper)

    return {
        'AUC': mean_ci(aucs),
        'Sensitivity': mean_ci(sens),
        'Specificity': mean_ci(specs),
        'PPV': mean_ci(ppvs),
        'NPV': mean_ci(npvs),
        'Accuracy': mean_ci(accs),
        'F1-score': mean_ci(f1s)
    }


# 示例使用：
# y_true = [...]  # Ground truth binary labels
# y_probs = [...]  # Predicted probabilities from model


results = bootstrap_metrics(y_true, y_probs, y_pred, n_bootstrap=2000)

for name, (mean, ci) in results.items():
    print(f"{name}: {mean:.3f} (95% CI: {ci[0]:.3f} ~ {ci[1]:.3f})")

plot_roc(y_true, y_probs)

if globals().get("_FOLD_CHILD_RUN", False):
    fold_k = int(globals().get("_CURRENT_FOLD_K", 0))
    summary_rows = globals().get("_SUMMARY_ROWS", [])
    summary_csv_path = globals().get("_SUMMARY_CSV_PATH", "")
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        summary_rows.append(empty_fold_row(fold_k))
    else:
        summary_rows.append(fold_metrics_to_row(fold_k, results))
    if summary_csv_path:
        pd.DataFrame(summary_rows).to_csv(
            summary_csv_path, index=False, encoding="utf-8-sig"
        )
        print(f"已更新汇总 CSV：{summary_csv_path}（当前 {len(summary_rows)} 折）")
    globals()["_SUMMARY_ROWS"] = summary_rows












