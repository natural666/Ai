import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from tensorflow.keras.saving import register_keras_serializable
import torch
import torch.nn as nn
import math
import traceback

app = Flask(__name__)


# ==========================================
# 0. 基于条件多元高斯分布的缺失值填充器
# ==========================================
class ConditionalGaussianImputer:
    """
    基于条件多元高斯分布的缺失值填充器。

    原理：假设特征向量 x 服从多元正态分布 N(μ, Σ)，将特征划分为
    已观测部分 x_o 和缺失部分 x_m，则缺失部分的条件期望为：
        E[x_m | x_o] = μ_m + Σ_mo · Σ_oo^{-1} · (x_o - μ_o)

    相较于简单的均值填充（E[x_m] = μ_m），条件高斯填充通过协方差
    矩阵中的跨特征关联信息，依据已观测特征对缺失特征进行自适应
    修正，从而产生更合理的估计值。

    当所有特征均缺失时，退化为边际均值填充。
    当协方差矩阵为对角矩阵（特征间无相关性）时，亦退化为均值填充。
    """

    def __init__(self, mean_vector, cov_matrix, feature_names):
        """
        参数:
            mean_vector: 训练集各特征的均值向量 (1D array, shape=[n])
            cov_matrix:  训练集特征的协方差矩阵 (2D array, shape=[n, n])
            feature_names: 特征名称列表
        """
        self.mean = np.array(mean_vector, dtype=np.float64)
        self.cov = np.array(cov_matrix, dtype=np.float64)
        self.feature_names = list(feature_names)
        self.n_features = len(feature_names)

    def impute(self, values_dict):
        """
        对缺失特征执行条件高斯填充。

        参数:
            values_dict: 字典 {特征名: 值}，缺失特征值为 None 或空字符串

        返回:
            filled_values: 填充后的完整特征向量 (numpy array)
            imputed_info:  填充元信息字典，包括使用的方法和各填充值
        """
        result = np.zeros(self.n_features, dtype=np.float64)
        observed_idx = []
        missing_idx = []
        missing_names = []

        for i, name in enumerate(self.feature_names):
            val = values_dict.get(name)
            if val is not None and str(val).strip() != '':
                try:
                    result[i] = float(val)
                    observed_idx.append(i)
                except (ValueError, TypeError):
                    missing_idx.append(i)
                    missing_names.append(name)
            else:
                missing_idx.append(i)
                missing_names.append(name)

        imputed_info = {
            'method': 'none',
            'imputed_features': [],
            'imputed_values': {}
        }

        # —— 无缺失：直接返回 ——
        if not missing_idx:
            return result, imputed_info

        # —— 全部缺失：退化为边际均值 ——
        if not observed_idx:
            result = self.mean.copy()
            imputed_info['method'] = 'marginal_mean'
            imputed_info['imputed_features'] = missing_names
            imputed_info['imputed_values'] = {
                name: round(float(self.mean[i]), 4)
                for i, name in zip(missing_idx, missing_names)
            }
            return result, imputed_info

        # —— 条件高斯填充 ——
        obs = np.array(observed_idx)
        mis = np.array(missing_idx)

        mu_o = self.mean[obs]
        mu_m = self.mean[mis]
        Sigma_oo = self.cov[np.ix_(obs, obs)]
        Sigma_mo = self.cov[np.ix_(mis, obs)]

        x_o = result[obs]

        try:
            # 使用伪逆以增强数值稳定性
            Sigma_oo_pinv = np.linalg.pinv(Sigma_oo)
            conditional_mean = mu_m + Sigma_mo @ Sigma_oo_pinv @ (x_o - mu_o)
            imputed_info['method'] = 'conditional_gaussian'
        except Exception:
            # 数值异常时退化为边际均值
            conditional_mean = mu_m
            imputed_info['method'] = 'marginal_mean_fallback'

        result[mis] = conditional_mean
        imputed_info['imputed_features'] = missing_names
        imputed_info['imputed_values'] = {
            name: round(float(conditional_mean[j]), 4)
            for j, name in enumerate(missing_names)
        }

        return result, imputed_info


# ==========================================
# 1. 加载火腿预测模型 (TensorFlow)
# ==========================================
@register_keras_serializable()
class GlobalAttentionPooling(Layer):
    def call(self, inputs):
        return tf.reduce_mean(inputs, axis=1)


MODEL_DIR = 'models'
custom_objs = {'GlobalAttentionPooling': GlobalAttentionPooling}

print("正在加载火腿模型...")
ham_models = {
    'elasticity': load_model(os.path.join(MODEL_DIR, 'ham_elasticity.keras'), custom_objects=custom_objs),
    'hardness': load_model(os.path.join(MODEL_DIR, 'ham_hardness.keras'), custom_objects=custom_objs),
    'chewiness': load_model(os.path.join(MODEL_DIR, 'ham_chewiness.keras'), custom_objects=custom_objs)
}
ham_scalers = {
    'elasticity': joblib.load(os.path.join(MODEL_DIR, 'scaler_y_elasticity.joblib')),
    'hardness': joblib.load(os.path.join(MODEL_DIR, 'scaler_y_hardness.joblib')),
    'chewiness': joblib.load(os.path.join(MODEL_DIR, 'scaler_y_chewiness.joblib'))
}
scaler_comp = joblib.load(os.path.join(MODEL_DIR, 'scaler_composition.joblib'))

# ---- 初始化火腿成分条件高斯填充器 ----
# 优先从预存文件加载训练集统计量；若不存在，则基于论文实验数据估算
ham_comp_features = ['moisture', 'protein', 'fat']
try:
    _ham_stats = joblib.load(os.path.join(MODEL_DIR, 'ham_comp_stats.joblib'))
    ham_comp_mean = _ham_stats['mean']
    ham_comp_cov = _ham_stats['cov']
    print("  → 火腿成分统计量已从预存文件加载")
except FileNotFoundError:
    # 基于论文第1章四种样品的实测成分数据估算均值与协方差
    _ham_raw = np.array([
        [70.13, 11.43, 13.51],   # HT-A
        [66.32, 12.20, 11.50],   # HT-B
        [61.40, 13.10,  9.70],   # HT-C
        [59.00, 14.46,  7.56],   # HT-D
    ])
    ham_comp_mean = _ham_raw.mean(axis=0)
    ham_comp_cov = np.cov(_ham_raw, rowvar=False)
    print("  → 火腿成分统计量由论文实验数据估算")

ham_imputer = ConditionalGaussianImputer(ham_comp_mean, ham_comp_cov, ham_comp_features)
print(f"  → 火腿成分填充器就绪（均值={np.round(ham_comp_mean, 2)}）")


def process_pressure_data(df):
    data = df.iloc[:, 0:1].values
    data = data[::5]
    data = (data - np.mean(data, axis=0)) / (np.std(data, axis=0) + 1e-9)
    return data.reshape(1, data.shape[0], data.shape[1])


# ==========================================
# 2. 加载酸奶预测模型 (PyTorch)
# ==========================================
class FeatureTokenizer(nn.Module):
    def __init__(self, num_features, d_model):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(num_features, d_model) / math.sqrt(d_model))
        self.bias = nn.Parameter(torch.zeros(num_features, d_model))

    def forward(self, x):
        return x.unsqueeze(-1) * self.weights.unsqueeze(0) + self.bias.unsqueeze(0)


class FTTransformer(nn.Module):
    def __init__(self, num_features, num_classes, d_model=64, nhead=4, num_layers=3, dropout=0.2):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                                                   dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.ReLU(), nn.Linear(d_model // 2, num_classes))

    def forward(self, x):
        x_emb = self.tokenizer(x)
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x_out = self.transformer(torch.cat((cls_tokens, x_emb), dim=1))
        return self.head(self.norm(x_out[:, 0, :]))


print("正在加载酸奶模型...")
yogurt_scaler = joblib.load(os.path.join(MODEL_DIR, 'yogurt_scaler.joblib'))
yogurt_le = joblib.load(os.path.join(MODEL_DIR, 'yogurt_le.joblib'))

yogurt_model = FTTransformer(num_features=11, num_classes=len(yogurt_le.classes_))
yogurt_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'yogurt_model.pth'), map_location=torch.device('cpu')))
yogurt_model.eval()

# ---- 初始化酸奶多模态特征条件高斯填充器 ----
yogurt_feature_names = [
    'hardness', 'elasticity', 'cohesiveness', 'chewiness',
    'ph', 'titratable_acidity', 'water_holding_capacity',
    'frequency', 'g_prime', 'g_double_prime', 'viscosity'
]
try:
    _yog_stats = joblib.load(os.path.join(MODEL_DIR, 'yogurt_feat_stats.joblib'))
    yogurt_feat_mean = _yog_stats['mean']
    yogurt_feat_cov = _yog_stats['cov']
    print("  → 酸奶特征统计量已从预存文件加载")
except FileNotFoundError:
    # 从 StandardScaler 提取均值与标准差
    yogurt_feat_mean = yogurt_scaler.mean_
    yogurt_feat_std = yogurt_scaler.scale_

    # 基于论文图2-9相关性热图的读数，构建近似相关系数矩阵
    n = len(yogurt_feature_names)
    approx_corr = np.eye(n)

    # 特征分组索引
    tpa_idx = [0, 1, 2, 3]      # hardness, elasticity, cohesiveness, chewiness
    phys_idx = [4, 5, 6]         # ph, titratable_acidity, whc
    rheo_idx = [7, 8, 9, 10]     # frequency, g_prime, g_double_prime, viscosity

    # TPA 组内：强正相关
    for i in tpa_idx:
        for j in tpa_idx:
            if i != j:
                approx_corr[i, j] = 0.92

    # 理化组内
    approx_corr[5, 6] = approx_corr[6, 5] = 0.90    # TA — WHC
    approx_corr[4, 5] = approx_corr[5, 4] = -0.91    # pH — TA
    approx_corr[4, 6] = approx_corr[6, 4] = -0.91    # pH — WHC

    # 流变组内：强正相关
    for i in rheo_idx:
        for j in rheo_idx:
            if i != j:
                approx_corr[i, j] = 0.95

    # TPA — 理化 跨组
    for i in tpa_idx:
        approx_corr[i, 4] = approx_corr[4, i] = -0.93   # TPA — pH
        approx_corr[i, 5] = approx_corr[5, i] = 0.90     # TPA — TA
        approx_corr[i, 6] = approx_corr[6, i] = 0.90     # TPA — WHC

    # TPA — 流变 跨组
    for i in tpa_idx:
        for j in rheo_idx:
            approx_corr[i, j] = approx_corr[j, i] = 0.88

    # 理化 — 流变 跨组
    for j in rheo_idx:
        approx_corr[4, j] = approx_corr[j, 4] = -0.88    # pH — 流变
        approx_corr[5, j] = approx_corr[j, 5] = 0.87      # TA — 流变
        approx_corr[6, j] = approx_corr[j, 6] = 0.87      # WHC — 流变

    # 相关系数矩阵 → 协方差矩阵: Σ_ij = r_ij × σ_i × σ_j
    yogurt_feat_cov = approx_corr * np.outer(yogurt_feat_std, yogurt_feat_std)

    # 确保协方差矩阵正半定（对称化 + 特征值修正）
    yogurt_feat_cov = (yogurt_feat_cov + yogurt_feat_cov.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(yogurt_feat_cov)
    eigvals = np.maximum(eigvals, 1e-8)
    yogurt_feat_cov = eigvecs @ np.diag(eigvals) @ eigvecs.T

    print("  → 酸奶特征统计量由 scaler + 近似相关矩阵构建")

yogurt_imputer = ConditionalGaussianImputer(yogurt_feat_mean, yogurt_feat_cov, yogurt_feature_names)
print(f"  → 酸奶特征填充器就绪（{len(yogurt_feature_names)} 维）")


# ==========================================
# 3. 置信度估计工具函数
# ==========================================

# MC Dropout 采样次数
MC_SAMPLES = 30


def predict_ham_with_confidence(pressure_input, comp_input):
    """
    使用 MC Dropout 对火腿回归模型进行不确定性估计。
    """
    results = {}
    for target in ['elasticity', 'hardness', 'chewiness']:
        preds = []
        for _ in range(MC_SAMPLES):
            pred = ham_models[target]([pressure_input, comp_input], training=True)
            rescaled_val = ham_scalers[target].inverse_transform(pred.numpy())[0][0]
            preds.append(float(rescaled_val))

        mean_val = float(np.mean(preds))
        std_val = float(np.std(preds))

        ci_lower = round(mean_val - 1.96 * std_val, 2)
        ci_upper = round(mean_val + 1.96 * std_val, 2)

        if abs(mean_val) > 1e-6:
            cv = std_val / abs(mean_val)
        else:
            cv = 0.0
        confidence_pct = round(max(0.0, min(1.0, 1.0 - cv)) * 100, 1)

        is_deterministic = std_val < 1e-6

        results[target] = {
            'mean': round(mean_val, 2),
            'std': round(std_val, 4),
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'confidence': confidence_pct,
            'deterministic': is_deterministic
        }

    return results


def predict_yogurt_with_confidence(x_scaled, mc_samples=MC_SAMPLES):
    """
    酸奶分类模型的 MC Dropout 置信度估计。
    """
    x_tensor = torch.FloatTensor(x_scaled)

    yogurt_model.train()
    all_probs = []
    for _ in range(mc_samples):
        with torch.no_grad():
            logits = yogurt_model(x_tensor)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs)
    yogurt_model.eval()

    avg_probs = torch.stack(all_probs).mean(dim=0)
    std_probs = torch.stack(all_probs).std(dim=0)

    top_confidence, top_idx = avg_probs.max(dim=1)
    predicted_class = yogurt_le.inverse_transform([top_idx.item()])[0]

    class_probs = {}
    class_stds = {}
    for i, cls_name in enumerate(yogurt_le.classes_):
        class_probs[str(cls_name)] = round(avg_probs[0][i].item() * 100, 1)
        class_stds[str(cls_name)] = round(std_probs[0][i].item() * 100, 1)

    sorted_probs = dict(sorted(class_probs.items(), key=lambda x: x[1], reverse=True))

    return {
        'predicted_class': str(predicted_class),
        'confidence': round(top_confidence.item() * 100, 1),
        'class_probabilities': sorted_probs,
        'class_stds': class_stds
    }


# ==========================================
# 4. API 路由
# ==========================================
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict_ham', methods=['POST'])
def predict_ham():
    try:
        pressure_file = request.files['pressure_file']

        moisture_str = request.form.get('moisture', '').strip()
        protein_str = request.form.get('protein', '').strip()
        fat_str = request.form.get('fat', '').strip()

        # ---- 条件高斯填充（替代原有的均值填充） ----
        comp_values = {
            'moisture': moisture_str or None,
            'protein': protein_str or None,
            'fat': fat_str or None
        }
        comp_filled, impute_info = ham_imputer.impute(comp_values)

        moisture = comp_filled[0]
        protein = comp_filled[1]
        fat = comp_filled[2]

        df_pressure = pd.read_excel(pressure_file, header=None)
        pressure_input = process_pressure_data(df_pressure)

        comp_scaled = scaler_comp.transform(np.array([[moisture, protein, fat]]))
        comp_input = comp_scaled

        # 使用 MC Dropout 获取带置信度的预测结果
        results = predict_ham_with_confidence(pressure_input, comp_input)

        return jsonify({
            'status': 'success',
            'data': results,
            'imputation': impute_info
        })
    except Exception as e:
        print("火腿模型预测发生异常：")
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/predict_yogurt', methods=['POST'])
def predict_yogurt():
    try:
        req_data = request.json

        # ---- 构建特征值字典 ----
        raw_values = {}
        for name in yogurt_feature_names:
            val = req_data.get(name, '')
            raw_values[name] = val if (val is not None and str(val).strip() != '') else None

        # 校验必填参数（TPA 四项）
        for key in ['hardness', 'elasticity', 'cohesiveness', 'chewiness']:
            if raw_values[key] is None:
                raise ValueError(f"缺少必填参数: {key}")

        # ---- 条件高斯填充（替代原有的均值填充） ----
        features_filled, impute_info = yogurt_imputer.impute(raw_values)

        x_scaled = yogurt_scaler.transform(np.array([features_filled]))

        # 使用 MC Dropout 获取带置信度的预测结果
        result = predict_yogurt_with_confidence(x_scaled)

        return jsonify({
            'status': 'success',
            'iddsi': result['predicted_class'],
            'confidence': result['confidence'],
            'class_probabilities': result['class_probabilities'],
            'class_stds': result['class_stds'],
            'imputation': impute_info
        })
    except Exception as e:
        print("酸奶模型预测发生异常：")
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
