from datetime import datetime

import pandas as pd
from torch.utils.data import DataLoader, ConcatDataset
import Feature_extraction.video_feature as df
import Feature_extraction.BP_label as BP_label
import Feature_extraction.Feature_classification as classf
import Feature_extraction.audiotransormer as audiotransormer
import Feature_extraction.model as LOSS1
import os
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置 Matplotlib 使用 SimHei 字体（黑体）
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False  # 防止负号显示为乱码


def train_and_evaluate(val_index, image_save_path, csv_save_path):
    # 数据路径设置
    data_dir = "D:/A-cv/Multimodal/data"
    output_dir = "D:/A-cv/Multimodal/Feature_extraction/checkpoints/result"

    # 加载聚类结果文件
    cluster_result_path = os.path.join(output_dir, r"D:\A-cv\Multimodal\pretreatment\patient_clusters_sbp.csv")
    cluster_df = pd.read_csv(cluster_result_path)

    # 初始化设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 只选择聚类类别为1的样本
    cluster_1_subjects = cluster_df[cluster_df['Cluster'] == 1]['Patient_ID'].tolist()
    subject_ids = [f"{int(sub_id):02d}" for sub_id in cluster_1_subjects]  # 确保格式为01,02,...

    print(f"将加载聚类类别1的样本: {subject_ids}")

    # 初始化存储容器
    all_dataset = []

    # 遍历所有样本加载数据
    for sub_id in subject_ids:
        # 构建文件路径
        image_path = os.path.join(data_dir, "padding", sub_id)
        csv_path = os.path.join(data_dir, "csv", f"{sub_id}.csv")
        wav_path = os.path.join(data_dir, "wav", f"{sub_id}.wav")
        bp_path = os.path.join(data_dir, "BP_label", f"{sub_id}_output.csv")

        # 提取特征
        img_feat = df.img_extract(image_path).extract_features()
        len_img_feat = len(img_feat)  # 输出image长度

        audio_feat = audiotransormer.AudioModelProcessor(csv_path, wav_path).evaluate()
        len_audio_feat = len(audio_feat)  # 输出audio长度

        sbp_label = BP_label.BP_label(bp_path).SBP_label()
        len_sbp_label = len(sbp_label)  # 输出sbp长度

        dbp_label = BP_label.BP_label(bp_path).DBP_label()
        len_dbp_label = len(dbp_label)  # 输出dbp长度

        # 确保特征长度一致
        length_min = min(len_img_feat, len_audio_feat, len_sbp_label, len_dbp_label)
        img_feat = img_feat[:length_min]
        audio_feat = audio_feat[:length_min]
        sbp_label = torch.tensor(sbp_label[:length_min])
        dbp_label = torch.tensor(dbp_label[:length_min])

        print(f"\n患者 {sub_id} 特征维度:")
        print(f"图像特征: {img_feat.shape}")
        print(f"音频特征: {audio_feat.shape}")
        print(f"SBP标签: {sbp_label.shape}")
        print(f"DBP标签: {dbp_label.shape}")

        # 标准化特征
        scaler = StandardScaler()
        img_feat = torch.tensor(scaler.fit_transform(img_feat.cpu().numpy()))
        audio_feat = torch.tensor(scaler.fit_transform(audio_feat.cpu().numpy()))

        # 数据量能够适应时间步
        n_samples = len(img_feat)
        n_keep = n_samples - (n_samples % 16)

        # 截断所有张量
        audio_feat = audio_feat[:n_keep]
        img_feat = img_feat[:n_keep]
        sbp_label = sbp_label[:n_keep]
        dbp_label = dbp_label[:n_keep]

        # 构建单个的数据集
        dataset = TensorDataset(img_feat, audio_feat, sbp_label)
        all_dataset.append(dataset)

    print(f"\n总加载数据集数量: {len(all_dataset)}")

    # 划分训练集和验证集 (留一法)
    train_indices = [i for i in range(len(all_dataset)) if i != val_index]
    # 合并训练集数据
    train_dataset = ConcatDataset([all_dataset[i] for i in train_indices])
    val_dataset = all_dataset[val_index]

    # 创建DataLoader
    batch_size = 128
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True if torch.cuda.is_available() else False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True if torch.cuda.is_available() else False
    )

    # 打印数据集信息
    print(f"\n数据集划分结果：")
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"验证集样本数: {len(val_dataset)}")
    print(f"训练批次数: {len(train_loader)}")
    print(f"验证批次数: {len(val_loader)}")

    # 假设模型已定义
    model = classf.CombinedModel_colony().cuda()
    criterion = LOSS1.HybridLoss(model=model, alpha=0.6)  # 替换原L1Loss
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    epochs = 300

    # 训练过程
    all_val_predictions = []
    all_val_targets = []

    best_val_loss = float('inf')

    # 训练循环
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_idx, (audio, image, labels) in enumerate(train_loader):
            audio, image = audio.cuda(), image.cuda()
            labels = labels.float().cuda()

            # 前向传播
            outputs = model(audio, image).squeeze(1)

            # 计算损失
            loss = criterion(outputs, labels)

            # 反向传播
            # 梯度累积（每2步更新一次）
            loss = loss / 2
            loss.backward()

            if (batch_idx + 1) % 2 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪
                optimizer.step()
                optimizer.zero_grad()

            running_loss += loss.item() * 2

        # 验证集评估
        model.eval()
        val_loss = 0.0
        fold_val_preds = []
        fold_val_targets = []
        with torch.no_grad():
            for audio, image, labels in val_loader:
                audio, image = audio.cuda(), image.cuda()
                labels = labels.float().cuda()

                outputs = model(audio, image).squeeze(1)
                val_loss += criterion(outputs, labels).item()

                # 记录最后一次epoch的预测
                if epoch == epochs - 1:
                    fold_val_preds.extend(outputs.cpu().numpy())
                    fold_val_targets.extend(labels.cpu().numpy())

        # 记录验证结果
        if epoch == epochs - 1:
            all_val_predictions = np.array(fold_val_preds)
            all_val_targets = np.array(fold_val_targets)

        # 打印统计信息
        avg_train_loss = running_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{current_time}] Epoch [{epoch + 1}/{epochs}] "
              f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # 记录最好的验证集损失
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss

    # 可视化最后一次验证结果
    # 创建图形并设置子图布局
    fig, axs = plt.subplots(2, 1, figsize=(10, 12))

    # 第一个子图：散点图和参考线
    axs[0].scatter(all_val_targets, all_val_predictions, alpha=0.6)
    axs[0].plot([min(all_val_targets), max(all_val_targets)],
                [min(all_val_targets), max(all_val_targets)], 'r--')
    axs[0].set_xlabel('True Values')
    axs[0].set_ylabel('Predictions')
    axs[0].set_title('Predicted vs True Values on Validation Set')
    axs[0].grid(True)

    # 第二个子图：折线图
    axs[1].plot(all_val_targets, label='True Values', marker='o', linestyle='-', color='b')
    axs[1].plot(all_val_predictions, label='Predictions', marker='x', linestyle='--', color='r')
    axs[1].set_xlabel('index')
    axs[1].set_ylabel('value')
    axs[1].set_title('Comparison of actual and predicted values')
    axs[1].legend()
    axs[1].grid(True)

    # 显示图形
    plt.tight_layout()
    plt.savefig(image_save_path, dpi=300)
    plt.show()

    # 计算评估指标
    mae = np.mean(np.abs(all_val_predictions - all_val_targets))
    rmse = np.sqrt(np.mean((all_val_predictions - all_val_targets) ** 2))
    r2 = r2_score(all_val_targets, all_val_predictions)
    df_csv = pd.DataFrame({
        'Predictions': all_val_predictions,
        'Targets': all_val_targets
    })
    # 保存为CSV文件
    df_csv.to_csv(csv_save_path, index=False)
    print(f"\nFinal Validation Metrics:")
    print(f"MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")


if __name__ == '__main__':

    for i in range(0, 50):
        print(i)
        train_and_evaluate(val_index=i,
                           image_save_path=r'D:\A-cv\Multimodal\Feature_extraction\result\colony\\' + str(i+1) + '.jpg',
                           csv_save_path=r'D:\A-cv\Multimodal\Feature_extraction\result\colony\\' + str(i+1) + '.csv')
