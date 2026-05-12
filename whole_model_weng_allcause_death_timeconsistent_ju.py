from torch.utils.data import Dataset
import os
import traceback
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import mini_transformer_weng
import ast

import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 与 RNN_weng_npz_ju.py 一致：fold_1_OUTCOME.npz … fold_10_OUTCOME.npz
NPZ_ROOT = r"D:\\Weng\\ju\\10 fold"
NPZ_NAME_TEMPLATE = "fold_{fold}_OUTCOME.npz"
RUN_SINGLE_NPZ_PATH = ""
SAVE_DIR = r"D:\my_code\processed_data\output transformer ju"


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
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
    f1_score,
    roc_curve,
    ConfusionMatrixDisplay,
)


def generate_square_subsequent_mask(sz):
    """
    生成下三角掩码，用于 Transformer 解码器中的 tgt_mask。
    sz: tgt 序列长度
    返回: [sz, sz] 的掩码矩阵
    """
    mask = torch.triu(torch.ones(sz, sz), diagonal=1)
    mask = mask.masked_fill(mask == 1, float("-inf"))
    return mask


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
            plt.show()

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
            # src = src.to(device)
            # tgt = tgt.to(device)

            parsed_lists_src = src
            # 转成tensor，默认dtype可根据需要调整

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            parsed_lists_src = src
            # 转成tensor，默认dtype可根据需要调整
            batch_tensor_src = torch.tensor(parsed_lists_src, dtype=torch.long)

            parsed_lists_tgt = []
            for tgt_sub in tgt:
                if isinstance(tgt_sub, str):
                    parsed_lists_tgt.append(ast.literal_eval(tgt_sub))
                elif torch.is_tensor(tgt_sub):
                    parsed_lists_tgt.append(tgt_sub.tolist())  # 转成list
                else:
                    # 根据实际情况处理
                    raise TypeError(f"Unexpected type {type(tgt_sub)}")

            # parsed_lists_tgt = [ast.literal_eval(tgt_sub) for tgt_sub in tgt]
            # 转成tensor，默认dtype可根据需要调整
            batch_tensor_tgt = torch.tensor(parsed_lists_tgt, dtype=torch.long)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            batch_tensor_tgt = batch_tensor_tgt.to(device)

            src = batch_tensor_src
            tgt = batch_tensor_tgt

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
            plt.show()'''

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


def plot_roc(y_true, y_prob, save_path=None):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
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
    title = "Transformer with time series + covariates (JU 10-fold outcome)."
    rows.append([title, "", "", ""])

    blocks = [
        (1, 2, 3),
        (4, 5, 6),
        (7, 8, 9),
    ]
    for a, b, c in blocks:
        rows.append(["", f"Fold{a}", f"Fold{b}", f"Fold{c}"])
        for label, prefix in _TRANSFORMER_PRES_METRICS:
            row = [
                label,
                _transformer_pres_fold_cell(by_fold[a], prefix),
                _transformer_pres_fold_cell(by_fold[b], prefix),
                _transformer_pres_fold_cell(by_fold[c], prefix),
            ]
            rows.append(row)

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
        src_abs = os.path.abspath(src_path)
        src_dir = os.path.dirname(src_abs)
        src_name = os.path.splitext(os.path.basename(src_abs))[0]
        out_path = os.path.join(src_dir, f"{src_name}_presentation.csv")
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


def run_one_fold(fold_k, ju_fold_outcome_npz, fold_save_dir, num_epochs=20):
    loss_list = []
    os.makedirs(fold_save_dir, exist_ok=True)

    fold_outcome_npz = np.load(ju_fold_outcome_npz, allow_pickle=True)

    X_ts_train = fold_outcome_npz["X_ts_train"]
    X_cov_train = fold_outcome_npz["X_cov_train"]
    y_train = fold_outcome_npz["y_train"]
    X_ts_test = fold_outcome_npz["X_ts_test"]
    X_cov_test = fold_outcome_npz["X_cov_test"]
    y_test = fold_outcome_npz["y_test"]

    ju_cov_column_names = np.asarray(fold_outcome_npz["cov_columns"], dtype=object)
    print("JU npz:", ju_fold_outcome_npz)
    print("X_ts_train shape:", X_ts_train.shape)
    print("cov columns:", ju_cov_column_names.tolist())

    X_ts_train_seq = np.transpose(X_ts_train, (0, 2, 1))
    X_ts_train_seq = np.nan_to_num(X_ts_train_seq, nan=0.0, posinf=0.0, neginf=0.0)
    outcome_train = y_train

    train_labels = torch.tensor(outcome_train)
    print(torch.bincount(train_labels))

    X_cov_train_df = pd.DataFrame(X_cov_train)
    X_cov_train_df = X_cov_train_df.replace({"M": 0, "F": 1, "男": 0, "女": 1})
    covariates_list = X_cov_train_df.values.tolist()

    X_ts_test_seq = np.transpose(X_ts_test, (0, 2, 1))
    X_ts_test_seq = np.nan_to_num(X_ts_test_seq, nan=0.0, posinf=0.0, neginf=0.0)
    outcome_test = y_test

    X_cov_test_df = pd.DataFrame(X_cov_test)
    X_cov_test_df = X_cov_test_df.replace({"M": 0, "F": 1, "男": 0, "女": 1})
    covariates_list_test = X_cov_test_df.values.tolist()

    train_y_t = torch.tensor(outcome_train, dtype=torch.float32)
    train_num_pos = int((train_y_t == 1).sum().item())
    train_num_neg = int((train_y_t == 0).sum().item())
    train_num_pos = max(train_num_pos, 1)
    train_num_neg = max(train_num_neg, 1)
    pos_weight_val = train_num_neg / train_num_pos
    pos_weight_val = float(min(pos_weight_val, 50.0))
    print(
        f"train pos/neg: {train_num_pos}/{train_num_neg}, "
        f"BCE pos_weight={pos_weight_val:.4f}"
    )

    dataset = SeqDataset(X_ts_train_seq, outcome_train, covariates_list)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, drop_last=True)

    model = mini_transformer_weng.Transformer(
        tgt_vocab=3, d_model=30, N=6, heads=15
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight_val, device=device)
    )
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    grad_clip_norm = 1.0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0

        for batch_idx, (src, tgt, cov) in enumerate(dataloader):
            src = src.to(device)
            tgt = tgt.to(device).float()
            cov = cov.to(device).float()

            src = torch.nan_to_num(src, nan=0.0, posinf=0.0, neginf=0.0)
            cov = torch.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)

            optimizer.zero_grad()

            logits, cls_vectors, attn_maps = model(src, tgt, cov)

            if logits.dim() == 2 and logits.size(1) == 1:
                logits = logits.squeeze(1)

            logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)

            tgt = tgt.float().squeeze(1)

            loss = criterion(logits, tgt)

            if torch.isnan(loss):
                print(
                    f"[nan loss] batch={batch_idx} "
                    f"logits min/max={logits.min().item():.4f}/{logits.max().item():.4f} "
                    f"tgt min/max={tgt.min().item():.4f}/{tgt.max().item():.4f}"
                )
                break

            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1
            loss_list.append(loss.item())

            if batch_idx % 1 == 0:
                print(f"Epoch {epoch} Batch {batch_idx} Loss {loss.item():.4f}")

        avg_loss = total_loss / batch_count
        print(f"Epoch [{epoch+1}/{num_epochs}] Average Loss: {avg_loss:.4f}")

    torch.save(
        model.state_dict(),
        os.path.join(fold_save_dir, "model_weights.pth"),
    )

    dataset_test = SeqDataset(X_ts_test_seq, outcome_test, covariates_list_test)
    dataloader_test = DataLoader(
        dataset_test, batch_size=32, shuffle=True, drop_last=True
    )

    _, labels, probs = evaluate(
        model, dataloader_test, criterion, device, start_symbol_id=1
    )

    y_true = torch.cat(labels).reshape(-1).numpy()
    y_probs = torch.cat(probs).reshape(-1).numpy()

    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    youden_index = tpr - fpr
    best_threshold = thresholds[np.argmax(youden_index)]
    print(f"Best threshold = {best_threshold:.3f}")
    y_pred = (y_probs >= best_threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.savefig(
        os.path.join(fold_save_dir, "confusion_matrix.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        print("有效评估样本不足或仅单一类别，跳过 Bootstrap 统计。")
        return None

    results = bootstrap_metrics(y_true, y_probs, y_pred, n_bootstrap=2000)
    for name, (mean, ci) in results.items():
        print(f"{name}: {mean:.3f} (95% CI: {ci[0]:.3f} ~ {ci[1]:.3f})")

    plot_roc(
        y_true,
        y_probs,
        save_path=os.path.join(fold_save_dir, "roc_curve.png"),
    )

    return fold_metrics_to_row(fold_k, results)


if RUN_SINGLE_NPZ_PATH.strip():
    _npz_jobs = [(1, RUN_SINGLE_NPZ_PATH.strip())]
else:
    _npz_jobs = [
        (k, os.path.join(NPZ_ROOT, NPZ_NAME_TEMPLATE.format(fold=k)))
        for k in range(1, 11)
    ]

_summary_rows = []
_summary_csv_path = os.path.join(SAVE_DIR, "Transformer_10fold_allcause_death_metrics.csv")
NUM_EPOCHS = 20


def _flush_transformer_summary_csv():
    if not _summary_rows:
        return
    os.makedirs(SAVE_DIR, exist_ok=True)
    pd.DataFrame(_summary_rows).to_csv(
        _summary_csv_path, index=False, encoding="utf-8-sig"
    )
    print(
        f"已更新汇总 CSV：{_summary_csv_path}（当前 {len(_summary_rows)} 折）"
    )


for _fold_k, _NPZ_PATH in _npz_jobs:
    try:
        _fold_save_dir = (
            SAVE_DIR
            if RUN_SINGLE_NPZ_PATH.strip()
            else os.path.join(SAVE_DIR, f"fold_{_fold_k}")
        )
        os.makedirs(_fold_save_dir, exist_ok=True)

        if not os.path.isfile(_NPZ_PATH):
            print(f"跳过 fold {_fold_k}：文件不存在 {_NPZ_PATH}")
            if not RUN_SINGLE_NPZ_PATH.strip():
                _summary_rows.append(empty_fold_row(_fold_k))
                _flush_transformer_summary_csv()
            continue

        print(f"\n========== fold {_fold_k} | {_NPZ_PATH} ==========\n")

        row = run_one_fold(_fold_k, _NPZ_PATH, _fold_save_dir, num_epochs=NUM_EPOCHS)
        if row is None:
            _summary_rows.append(empty_fold_row(_fold_k))
        else:
            _summary_rows.append(row)
        _flush_transformer_summary_csv()

    except Exception as _fold_exc:
        traceback.print_exc()
        print(
            f"fold {_fold_k} 运行失败，已写入该折空指标并继续：{_fold_exc}"
        )
        _summary_rows.append(empty_fold_row(_fold_k))
        _flush_transformer_summary_csv()

if _summary_rows:
    _flush_transformer_summary_csv()
    print(f"\n十折汇总已完成：{_summary_csv_path}")
    if not RUN_SINGLE_NPZ_PATH.strip():
        write_transformer_10fold_presentation_csv(_summary_csv_path)
else:
    print("警告：无任何折结果，未生成 Transformer_10fold_allcause_death_metrics.csv")









