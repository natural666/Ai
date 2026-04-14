"""
generate_imputer.py
=========================================================
在模型训练阶段运行此脚本，生成推理阶段所需的缺省值填充器。

本脚本生成以下文件（存放于 models/ 目录）：
  1. yogurt_knn_imputer.joblib  — 基于标准化训练数据拟合的 KNN 填充器
  2. ham_comp_median.joblib     — 火腿肠化学成分的中位数

使用方法:
  python generate_imputer.py \
      --yogurt_data  path/to/yogurt_train_features.csv \
      --ham_data      path/to/ham_composition.csv \
      --scaler        models/yogurt_scaler.joblib \
      --output_dir    models/
=========================================================
"""

import os
import argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import KNNImputer


def build_yogurt_knn_imputer(yogurt_csv_path, scaler_path, output_dir, k=5):
    """
    构建酸奶特征的 KNN 条件填充器。

    流程:
      1. 读取酸奶训练集的 11 维原始特征矩阵
      2. 使用训练阶段保存的 StandardScaler 对全部特征进行标准化
      3. 在标准化空间中拟合 KNNImputer (K=5, 欧氏距离)
      4. 保存拟合后的 KNNImputer 为 .joblib 文件

    推理阶段的使用逻辑:
      - 对用户已填写的特征进行标准化
      - 缺失特征标记为 NaN
      - KNNImputer 基于已有标准化特征计算欧氏距离，
        检索训练集中最近的 K 个样本，以其对应特征的均值填充缺失维度

    参数:
      yogurt_csv_path: 酸奶训练数据 CSV 文件路径
                       列顺序: hardness, elasticity, cohesiveness, chewiness,
                               ph, titratable_acidity, water_holding_capacity,
                               frequency, g_prime, g_double_prime, viscosity
      scaler_path: yogurt_scaler.joblib 的路径
      output_dir: 输出目录
      k: 近邻数量, 默认为 5
    """
    print(f"[1/3] 读取酸奶训练数据: {yogurt_csv_path}")
    df = pd.read_csv(yogurt_csv_path)
    X_train = df.values.astype(float)
    print(f"      训练样本数: {X_train.shape[0]}, 特征数: {X_train.shape[1]}")

    print(f"[2/3] 加载 StandardScaler 并标准化训练数据")
    scaler = joblib.load(scaler_path)
    X_train_scaled = scaler.transform(X_train)

    print(f"[3/3] 拟合 KNNImputer (K={k}, metric=nan_euclidean)")
    knn_imputer = KNNImputer(n_neighbors=k, weights='distance', metric='nan_euclidean')
    knn_imputer.fit(X_train_scaled)

    output_path = os.path.join(output_dir, 'yogurt_knn_imputer.joblib')
    joblib.dump(knn_imputer, output_path)
    print(f"      已保存 KNN 填充器: {output_path}")

    return knn_imputer


def build_ham_composition_median(ham_csv_path, output_dir):
    """
    计算火腿肠化学成分的中位数。

    中位数相较均值的优势:
      - 对偏态分布更鲁棒（食品成分数据常呈非正态分布）
      - 不受极端样品（如脂肪含量异常高/低的批次）影响
      - 当训练样本量较小时，中位数的估计偏差更小

    参数:
      ham_csv_path: 火腿成分数据 CSV 文件路径
                    列: moisture, protein, fat
      output_dir: 输出目录
    """
    print(f"[1/2] 读取火腿成分数据: {ham_csv_path}")
    df = pd.read_csv(ham_csv_path)

    print(f"[2/2] 计算各成分中位数")
    median_dict = {
        'moisture': float(df['moisture'].median()),
        'protein': float(df['protein'].median()),
        'fat': float(df['fat'].median())
    }
    print(f"      水分中位数: {median_dict['moisture']:.2f}%")
    print(f"      蛋白质中位数: {median_dict['protein']:.2f}%")
    print(f"      脂肪中位数: {median_dict['fat']:.2f}%")

    output_path = os.path.join(output_dir, 'ham_comp_median.joblib')
    joblib.dump(median_dict, output_path)
    print(f"      已保存中位数文件: {output_path}")

    return median_dict


def validate_knn_imputer(knn_imputer, scaler, X_train):
    """
    验证 KNN 填充器的有效性:
    随机遮蔽部分特征，对比 KNN 填充值与真实值的差异。
    """
    print("\n===== KNN 填充器验证 =====")
    X_scaled = scaler.transform(X_train)

    errors = []
    np.random.seed(42)
    for trial in range(min(50, len(X_scaled))):
        sample = X_scaled[trial].copy().reshape(1, -1)
        # 随机遮蔽 2~4 个选填特征 (索引 4~10)
        n_mask = np.random.randint(2, 5)
        mask_indices = np.random.choice(range(4, 11), size=n_mask, replace=False)
        true_vals = sample[0, mask_indices].copy()
        sample[0, mask_indices] = np.nan

        imputed = knn_imputer.transform(sample)
        imputed_vals = imputed[0, mask_indices]

        mae = np.mean(np.abs(true_vals - imputed_vals))
        errors.append(mae)

    mean_mae = np.mean(errors)
    print(f"  遮蔽验证 MAE (标准化空间): {mean_mae:.4f}")
    print(f"  该值越接近 0 表明 KNN 填充效果越好")
    print(f"  参考: 全局均值填充的 MAE 约为 0.5~1.0 (标准化空间)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='生成缺省值填充器')
    parser.add_argument('--yogurt_data', type=str, help='酸奶训练特征 CSV 文件路径')
    parser.add_argument('--ham_data', type=str, help='火腿成分 CSV 文件路径')
    parser.add_argument('--scaler', type=str, default='models/yogurt_scaler.joblib',
                        help='yogurt_scaler.joblib 路径')
    parser.add_argument('--output_dir', type=str, default='models/', help='输出目录')
    parser.add_argument('--k', type=int, default=5, help='KNN 近邻数')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.yogurt_data:
        print("\n====== 生成酸奶 KNN 填充器 ======")
        imputer = build_yogurt_knn_imputer(
            args.yogurt_data, args.scaler, args.output_dir, k=args.k
        )
        # 可选: 运行验证
        df_val = pd.read_csv(args.yogurt_data)
        scaler_val = joblib.load(args.scaler)
        validate_knn_imputer(imputer, scaler_val, df_val.values.astype(float))

    if args.ham_data:
        print("\n====== 生成火腿成分中位数 ======")
        build_ham_composition_median(args.ham_data, args.output_dir)

    print("\n全部完成。")
