import copy
import os
from datetime import datetime
import librosa
import numpy as np
import pandas as pd
import torch
from PIL import Image
from matplotlib import pyplot as plt, rcParams
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from torch import nn, optim
from torchvision import transforms
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.models import resnet50
from tqdm import tqdm

import Feature_extraction.BP_label as BP_label
from Feature_extraction.Feature_classification import FeatureClassificationCNN_LSTM, FeatureClassificationLSTM_CNN
from Feature_extraction.audiotransormer import extract_mel_spectrogram
from Feature_extraction.model import ACmix, CrossModalFusion, EnhancedCrossModalFusion

# 图像预处理流水线
image_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# 音频预处理
class Feature_audio:
    def __init__(self, csv_file, wav_file):
        """
        初始化方法，仅加载 csv 文件、音频文件及其片段
        :param csv_file: 包含音频时间段的 csv 文件路径
        :param wav_file: 目标音频文件路径
        """
        # 读取 csv 文件
        self.df = pd.read_csv(csv_file)
        self.df = self.df[self.df.iloc[:, 2] == 0]
        # print(self.df)
        self.first_column = self.df.iloc[:, 0].dropna()  # 获取第一列数据，去除 NaN
        # print(self.first_column)
        # 加载音频文件
        self.audio_data, self.sample_rate = librosa.load(wav_file, sr=None)
        # print(f"采样频率：{self.sample_rate} Hz")

        # 设置每个片段的目标长度（10000个采样点）
        self.target_length = 8000

        # 初始化音频片段列表
        self.audio_segments = self._extract_audio_segments()

    def _extract_audio_segments(self):
        """
        提取音频片段并确保每个片段的长度一致
        :return: 处理后的音频片段列表
        """
        audio_segments = []
        for i in range(len(self.first_column)):
            start_time = self.first_column.iloc[i]
            start_sample = int(start_time * self.sample_rate)

            # 如果这是最后一个片段，就用音频的结尾作为 end_sample
            if i + 1 < len(self.first_column):
                next_start_time = self.first_column.iloc[i + 1]
                end_sample = int(next_start_time * self.sample_rate)
            else:
                end_sample = len(self.audio_data)

            # 截取音频片段
            data_subset = self.audio_data[start_sample:end_sample]

            # 如果片段长度不足 target_length，补零
            if len(data_subset) < self.target_length:
                data_subset = np.pad(data_subset, (0, self.target_length - len(data_subset)), mode='constant')
            # 如果片段超过 target_length，截断到 target_length
            elif len(data_subset) > self.target_length:
                data_subset = data_subset[:self.target_length]

            # 将处理后的片段添加到列表中
            audio_segments.append(data_subset)
        return audio_segments

    def extract_feature(self):
        all_feature = []
        for segment in self.audio_segments:
            # 计算mel频谱系数
            mel_spec = extract_mel_spectrogram(segment)
            all_feature.append(mel_spec)

        # 使用torch.stack沿着新的维度堆叠所有张量，形成一个形状为 (n, 128, 16) 的张量
        features_tensor = torch.stack(all_feature)
        # print(features_tensor.shape)
        return features_tensor


# 构建对应的数据集
class ImageDataset(Dataset):
    def __init__(self, image_folder, transform):
        """
        Args:
            image_folder (str): 存放图像的文件夹路径
            transform (callable, optional): 可选的图像预处理方法
        """
        self.image_folder = image_folder
        self.image_paths = [os.path.join(image_folder, fname) for fname in os.listdir(image_folder) if
                            fname.endswith(('.png', '.jpg', '.jpeg'))]
        self.transform = transform

    def __len__(self):
        """返回数据集的大小"""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """返回特定索引的图像数据和标签"""
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')  # 打开图像并转换为RGB

        if self.transform:
            image = self.transform(image)  # 如果有变换（如归一化），应用它

        return image


class AUDIODataset(Dataset):
    def __init__(self, csv_file, wav_file):
        self.csv_file = csv_file
        self.wav_file = wav_file
        self.mel_audio = Feature_audio(csv_file, wav_file)
        self.mel_audio_tensor = self.mel_audio.extract_feature()
        print(self.mel_audio_tensor.shape)

    def __len__(self):
        return len(self.mel_audio_tensor)

    def __getitem__(self, idx):
        mel_feature = self.mel_audio_tensor[idx]
        return mel_feature


class AlignedMultimodalDataset(Dataset):
    def __init__(self, audio_dataset, image_dataset, sbp_labels, dbp_labels):
        """
        多模态对齐数据集（修正版）
        :param image_dataset: 图像数据集对象
        :param audio_dataset: 音频数据集对象
        :param sbp_labels: 收缩压标签列表/数组
        :param dbp_labels: 舒张压标签列表/数组
        """
        # 计算最小公共长度
        self.min_length = min(
            len(image_dataset),
            len(audio_dataset),
            len(sbp_labels),
            len(dbp_labels)
        )

        # 确保数据集长度是16的倍数
        self.min_length = self.min_length - (self.min_length % 16)

        # 创建截断后的子数据集
        self.audio_dataset = Subset(audio_dataset, range(self.min_length))
        self.image_dataset = Subset(image_dataset, range(self.min_length))

        # 处理标签数据
        self.sbp_labels = torch.tensor(sbp_labels[:self.min_length]).float()
        #self.dbp_labels = torch.tensor(dbp_labels[:self.min_length]).float()

    def __len__(self):
        return self.min_length

    def __getitem__(self, idx):
        """
        返回格式：
        (图像张量, 音频特征张量, SBP标签, DBP标签)
        """
        audio = self.audio_dataset[idx]
        image = self.image_dataset[idx]

        # 统一音频特征维度 (通道数, 频率, 时间)
        if audio.dim() == 2:
            audio = audio.unsqueeze(0)

        return (
            audio,
            image,
            self.sbp_labels[idx],
            #self.dbp_labels[idx]
        )


# 图像特征提取网络
class ResNet50WithAttention(nn.Module):
    def __init__(self, suppress_dark_threshold=0.1):
        super().__init__()
        # 加载预训练ResNet50骨架
        self.base = resnet50(pretrained=True)

        # 移除原始全连接层
        self.base.fc = nn.Identity()

        # 增加空间注意力抑制模块（抑制暗区响应）
        self.dark_suppressor = SpatialDarkSuppressor(
            in_channels=2048,  # ResNet50最终特征通道数
            threshold=suppress_dark_threshold
        )

        # 增加通道注意力
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2048, 128, 1),
            nn.ReLU(),
            nn.Conv2d(128, 2048, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 输入预处理：增强低亮度区域对比度
        x = self._contrast_enhance(x)

        # ResNet50特征提取
        x = self.base.conv1(x)
        x = self.base.bn1(x)
        x = self.base.relu(x)
        x = self.base.maxpool(x)

        x = self.base.layer1(x)
        x = self.base.layer2(x)
        x = self.base.layer3(x)
        x = self.base.layer4(x)  # [B, 2048, 7, 7]

        # 通道注意力
        channel_att = self.channel_att(x)
        x = x * channel_att

        # 空间暗区抑制
        x = self.dark_suppressor(x)

        # 全局平均池化 + 降维
        x = self.base.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def _contrast_enhance(self, x):
        """增强低对比度区域（削弱纯黑区域）"""
        # 使用CLAHE思想进行自适应直方图调整
        x = x * 0.8 + 0.2 * (x - x.min()) / (x.max() - x.min() + 1e-6)
        return torch.clamp(x, 0, 1)


class SpatialDarkSuppressor(nn.Module):
    """抑制暗区空间注意力模块"""

    def __init__(self, in_channels, threshold=0.1):
        super().__init__()
        self.threshold = threshold
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

    def forward(self, x):
        # 生成空间注意力掩码
        att_mask = torch.sigmoid(self.conv(x))  # [B, 1, H, W]

        # 生成暗区抑制掩码（亮度低于阈值时衰减）
        suppress_mask = torch.where(
            x.mean(dim=1, keepdim=True) < self.threshold,
            torch.ones_like(att_mask) * 0.2,  # 暗区权重衰减
            torch.ones_like(att_mask)
        )

        return x * att_mask * suppress_mask


class img_extract(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_net = ResNet50WithAttention(suppress_dark_threshold=0.15)

        # 输出适配层（保持输出512维）
        self.output_proj = nn.Linear(2048, 512)

    def forward(self, x):
        features = self.feature_net(x)
        return self.output_proj(features)


# 音频特征提取网络
class aud_extract(nn.Module):
    def __init__(self, input_dim, model_dim, num_heads, num_layers):
        super(aud_extract, self).__init__()

        self.embedding = nn.Linear(input_dim, model_dim)  # 输入特征维度 -> Transformer模型维度
        self.positional_encoding = nn.Parameter(torch.zeros(1, 5000, model_dim))  # 位置编码

        self.transformer_blocks = nn.ModuleList(
            [nn.TransformerEncoderLayer(d_model=model_dim, nhead=num_heads) for _ in range(num_layers)]
        )

    def forward(self, x):
        # x形状: (batch_size, seq_len, feature_dim)
        x = x.squeeze(1)
        x = x.permute(0, 2, 1)  # (batch_size, seq_len, feature_dim)

        x = self.embedding(x)  # (batch_size, seq_len, model_dim)
        x = x + self.positional_encoding[:, :x.size(1), :]  # 添加位置编码

        # TransformerEncoder的输入形状是(seq_len, batch_size, model_dim)
        x = x.permute(1, 0, 2)  # (seq_len, batch_size, model_dim)

        # Transformer编码
        for layer in self.transformer_blocks:
            x = layer(x)

        # 返回Transformer编码后的特征向量（可以选择最后一帧或池化）
        x = x.mean(dim=0)  # 取所有帧的平均作为特征向量
        return x


# 多模态训练网络
class FE_CombinedModel(nn.Module):
    def __init__(self):
        super().__init__()
        # image特征提取网络
        self.img_model = img_extract()

        # audio特征提取网络
        self.aud_model = aud_extract(input_dim=128, model_dim=512, num_heads=8, num_layers=6)

        # 多模态融合模块
        self.fusion_net = EnhancedCrossModalFusion(
            audio_dim=512,
            image_dim=512,
            hidden_dim=512
        )

        # 分类网络（调整input_size匹配融合特征维度）
        self.classifier = FeatureClassificationLSTM_CNN(
            lstm_hidden_size=256,
            lstm_num_layers=2
        )
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, audio_feat, image_feat):
        """
        输入：
        audio_feat: [B, 512] 音频特征
        image_feat: [B, 512] 图像特征
        输出：
        logits: [B, 1] 分类结果
        """
        # 图像特征提取
        image_feature = self.img_model(image_feat)

        # 音频特征提取
        audio_feature = self.aud_model(audio_feat)

        # 特征融合
        fused_feat = self.fusion_net(audio_feature, image_feature)  # [B, 512]
        fused_feat = self.dropout(fused_feat)
        # 分类预测
        x = self.classifier(fused_feat)
        # print("结果", x)

        return x


def train_and_evaluate(image_file, csv_file, wav_file, BP_file, result_image_path, result_csv_path, epochs=50,
                       batch_size=64):
    # 设置 Matplotlib 使用 SimHei 字体（黑体）
    rcParams['font.sans-serif'] = ['SimHei']
    rcParams['axes.unicode_minus'] = False  # 防止负号显示为乱码

    # img和aud预处理
    image_dataset = ImageDataset(image_file, image_transform)
    print("image_dataset长度：", len(image_dataset))
    # 处理音频特征
    audio_dataset = AUDIODataset(csv_file, wav_file)
    print("audio_dataset长度", len(audio_dataset))
    # 读取标签文件
    BP_labels = BP_label.BP_label(BP_file)
    SBP_label = BP_labels.SBP_label()
    DBP_label = BP_labels.DBP_label()
    # 构造融合dataset
    dataset = AlignedMultimodalDataset(audio_dataset, image_dataset, SBP_label, DBP_label)
    print(len(dataset))

    model = FE_CombinedModel()
    print(model)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型的总参数量: {total_params}")

    # 设置交叉验证
    kfold = KFold(n_splits=4, shuffle=True, random_state=42)
    criterion = torch.nn.L1Loss()
    all_val_predictions = []
    all_val_targets = []
    all_gate = []
    prev_fold_weights = None  # 保存上一折最佳权重

    for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
        print(f'{"=" * 20} Fold [{fold + 1}/4] {"=" * 20}')

        # 创建子数据集
        train_subset = torch.utils.data.Subset(dataset, train_idx)
        val_subset = torch.utils.data.Subset(dataset, val_idx)

        # 创建数据加载器
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        # 初始化模型（继承上一折最佳权重）
        model = FE_CombinedModel().cuda()
        if prev_fold_weights is not None:  # 非第一折时加载历史权重
            model.load_state_dict(prev_fold_weights)
        optimizer = optim.Adam(model.parameters(), lr=0.0001)

        best_val_loss = float('inf')
        best_model_weights = copy.deepcopy(model.state_dict())
        val_loss_history = []

        # 训练循环
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0

            # 添加训练进度条
            train_loader_tqdm = tqdm(train_loader,
                                     desc=f'Fold {fold + 1}/{kfold.n_splits} Epoch {epoch + 1}/{epochs} [Train]')
            for audio, image, labels in train_loader_tqdm:
                audio, image = audio.cuda(), image.cuda()
                labels = labels.float().cuda()

                # 前向传播
                outputs = model(audio, image).squeeze(1)

                # 计算损失
                loss = criterion(outputs, labels)

                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                # 更新进度条信息
                train_loader_tqdm.set_postfix({'train_loss': f"{running_loss / (train_loader_tqdm.n + 1):.4f}"})

            # 验证集评估
            model.eval()
            val_loss = 0.0
            fold_val_preds = []
            fold_val_targets = []

            # 添加验证进度条
            val_loader_tqdm = tqdm(val_loader,
                                   desc=f'Fold {fold + 1}/{kfold.n_splits} Epoch {epoch + 1}/{epochs} [Val]')
            with torch.no_grad():
                for audio, image, labels in val_loader_tqdm:
                    audio, image = audio.cuda(), image.cuda()
                    labels = labels.float().cuda()

                    outputs = model(audio, image).squeeze(1)
                    val_loss += criterion(outputs, labels).item()
                    # 记录当前epoch的预测结果（用于早停情况）
                    fold_val_preds.extend(outputs.cpu().numpy())
                    fold_val_targets.extend(labels.cpu().numpy())

            # 保存当前epoch的验证结果
            all_val_predictions = fold_val_preds.copy()
            all_val_targets = fold_val_targets.copy()
            val_loss_history.append(val_loss / len(val_loader))

            avg_train_loss = running_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            gate_info = model.fusion_net.get_gate_info()
            audio_weight_percentage = (gate_info['values'] > 0.5).mean() * 100
            print(
                f"[{current_time}] Epoch [{epoch + 1}/{epochs}] | "
                f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
                f"Gate均值: {gate_info['mean']:.3f} | "
                f"音频权重占比: {audio_weight_percentage:.1f}%"
            )
            all_gate.append(audio_weight_percentage)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_weights = copy.deepcopy(model.state_dict())
                torch.save(
                    best_model_weights,
                    f'D:\A-cv\Multimodal\Feature_extraction\checkpoints\\result\\best_fold{fold}.pth'
                )

            # 早停机制
            if len(val_loss_history) > 15 and avg_val_loss > np.mean(val_loss_history[-5:]):
                print(f"Early stopping at epoch {epoch}")
                break

        # 更新跨折权重继承
        prev_fold_weights = best_model_weights

    # 可视化最后一次验证结果
    fig, axs = plt.subplots(2, 1, figsize=(10, 12))

    axs[0].scatter(all_val_targets, all_val_predictions, alpha=0.6)
    axs[0].plot([min(all_val_targets), max(all_val_targets)],
                [min(all_val_targets), max(all_val_targets)], 'r--')
    axs[0].set_xlabel('True Values')
    axs[0].set_ylabel('Predictions')
    axs[0].set_title('Predicted vs True Values on Validation Set')
    axs[0].grid(True)

    axs[1].plot(all_val_targets, label='True Values', marker='o', linestyle='-', color='b')
    axs[1].plot(all_val_predictions, label='Predictions', marker='x', linestyle='--', color='r')
    axs[1].set_xlabel('index')
    axs[1].set_ylabel('values')
    axs[1].set_title('Comparison of actual and predicted values')
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.savefig(result_image_path, dpi=300)
    plt.show()

    # 计算评估指标
    all_val_predictions = np.array(all_val_predictions)
    all_val_targets = np.array(all_val_targets)
    mae = np.mean(np.abs(all_val_predictions - all_val_targets))
    rmse = np.sqrt(np.mean((all_val_predictions - all_val_targets) ** 2))
    r2 = r2_score(all_val_targets, all_val_predictions)
    print(f"\nFinal Validation Metrics:")
    print(f"MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")

    data = {'Target': all_val_targets, 'Prediction': all_val_predictions}
    df = pd.DataFrame(data)
    df.to_csv(result_csv_path, index=False)
    df_gate = pd.DataFrame(all_gate)
    df_gate.to_csv("1.csv", index=False)
    return audio_weight_percentage


if __name__ == '__main__':
    # 假设 patient_id 从 1 到 50
    audio_weights = []

    for patient_id in range(1, 51):
        patient_id_str = str(patient_id).zfill(2)  # 让patient_id为两位数的字符串，例如'01', '02' 等

        audio_weight_percentage = train_and_evaluate(
            image_file=r'D:\A-cv\Multimodal\data\padding' + '\\' + patient_id_str,
            csv_file=r'D:\A-cv\Multimodal\data\csv' + '\\' + patient_id_str + '.csv',
            wav_file=r'D:\A-cv\Multimodal\data\wav' + '\\' + patient_id_str + '.wav',
            BP_file=r'D:\A-cv\Multimodal\data\BP_label' + '\\' + patient_id_str + '_output.csv',
            result_image_path=r'D:\A-cv\Multimodal\Feature_extraction\result\individual\SBP1\picture\patient_' + patient_id_str + '.png',
            result_csv_path=r'D:\A-cv\Multimodal\Feature_extraction\result\individual\SBP1\csv\patient_' + patient_id_str + '.csv'
        )

        # 打印每个患者的音频权重百分比
        print(audio_weight_percentage)
        audio_weights.append(audio_weight_percentage)
    audio_weights_df = pd.DataFrame(audio_weights, columns=['audio_weight_percentage'])

    # 保存 DataFrame 到 csv 文件
    csv_file_path = r'D:\A-cv\Multimodal\Feature_extraction\result\audio_weights_SBP.csv'
    audio_weights_df.to_csv(csv_file_path, index=False)

    print(f'Audio weight percentages saved to {csv_file_path}')
