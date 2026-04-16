"""
LDA（线性判别分析）实验
任务1: 西瓜数据集3.0α上的LDA实现
任务2: 多数据集上的逻辑回归、感知机、LDA对比实验 + t-SNE可视化
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============================================================
# 任务1: 手动实现LDA并在西瓜数据集3.0α上验证
# ============================================================

class LDA_Binary:
    """
    二分类LDA（线性判别分析）手动实现
    
    算法步骤（伪代码）:
    1. 按类别分组，计算各类均值向量 μ_0, μ_1
    2. 计算类内散度矩阵 S_w = Σ_0 + Σ_1
    3. 计算投影方向 w = S_w^{-1} (μ_0 - μ_1)
    4. 对新样本投影后，按距两类中心的距离分类
    """
    def __init__(self):
        self.w = None
        self.threshold = None

    def fit(self, X, y):
        classes = np.unique(y)
        assert len(classes) == 2, "仅支持二分类"
        
        X0 = X[y == classes[0]]
        X1 = X[y == classes[1]]
        
        mu0 = X0.mean(axis=0)
        mu1 = X1.mean(axis=0)
        
        # 类内散度矩阵
        S0 = (X0 - mu0).T @ (X0 - mu0)
        S1 = (X1 - mu1).T @ (X1 - mu1)
        Sw = S0 + S1
        
        # 投影方向 w = Sw^{-1} (mu0 - mu1)
        self.w = np.linalg.inv(Sw) @ (mu0 - mu1)
        self.w = self.w / np.linalg.norm(self.w)  # 归一化
        
        # 投影后的阈值（两类中心投影的均值）
        proj0 = X0 @ self.w
        proj1 = X1 @ self.w
        self.threshold = (proj0.mean() + proj1.mean()) / 2
        self.center0 = proj0.mean()
        self.center1 = proj1.mean()
        self.classes = classes
        return self

    def predict(self, X):
        proj = X @ self.w
        # 判断距哪个类中心更近
        pred = np.where(
            np.abs(proj - self.center0) < np.abs(proj - self.center1),
            self.classes[0], self.classes[1]
        )
        return pred

    def score(self, X, y):
        return (self.predict(X) == y).mean()


def task1_watermelon():
    print("=" * 60)
    print("任务1: 西瓜数据集3.0α — 手动实现LDA")
    print("=" * 60)
    
    df = pd.read_csv('西瓜数据集3.0a.csv')
    print(df.to_string(index=False))
    
    X = df[['密度', '含糖率']].values
    y = (df['好瓜'] == '是').astype(int).values  # 是=1, 否=0
    
    # 手动LDA
    lda = LDA_Binary()
    lda.fit(X, y)
    acc = lda.score(X, y)
    
    print(f"\n投影方向 w = {lda.w}")
    print(f"决策阈值 = {lda.threshold:.4f}")
    print(f"训练集准确率 = {acc:.4f} ({int(acc * len(y))}/{len(y)})")
    
    # 预测结果
    preds = lda.predict(X)
    df['预测'] = np.where(preds == 1, '是', '否')
    df['正确'] = df['好瓜'] == df['预测']
    print("\n逐样本预测结果:")
    print(df[['编号', '密度', '含糖率', '好瓜', '预测', '正确']].to_string(index=False))
    
    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 散点图 + 判别边界
    ax = axes[0]
    colors = {1: '#e74c3c', 0: '#3498db'}
    markers = {1: 'o', 0: 's'}
    labels = {1: '好瓜（是）', 0: '坏瓜（否）'}
    for cls in [1, 0]:
        mask = y == cls
        ax.scatter(X[mask, 0], X[mask, 1], c=colors[cls],
                   marker=markers[cls], s=80, label=labels[cls], edgecolors='k', linewidths=0.5)
    
    # 判别边界：w^T x = threshold  =>  w0*x + w1*y = threshold
    x_range = np.linspace(X[:, 0].min() - 0.05, X[:, 0].max() + 0.05, 200)
    if abs(lda.w[1]) > 1e-10:
        y_boundary = (lda.threshold - lda.w[0] * x_range) / lda.w[1]
        ax.plot(x_range, y_boundary, 'k--', linewidth=1.5, label='判别边界')
    
    ax.set_xlabel('密度', fontsize=12)
    ax.set_ylabel('含糖率', fontsize=12)
    ax.set_title('西瓜数据集3.0α — LDA判别边界', fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 投影分布图
    ax = axes[1]
    proj = X @ lda.w
    for cls in [1, 0]:
        mask = y == cls
        ax.scatter(proj[mask], np.zeros(mask.sum()) + (0.02 if cls == 1 else -0.02),
                   c=colors[cls], marker=markers[cls], s=80,
                   label=labels[cls], edgecolors='k', linewidths=0.5)
    ax.axvline(lda.threshold, color='k', linestyle='--', linewidth=1.5, label=f'阈值={lda.threshold:.3f}')
    ax.axvline(lda.center1, color='#e74c3c', linestyle=':', linewidth=1.5, alpha=0.7, label=f'好瓜中心={lda.center1:.3f}')
    ax.axvline(lda.center0, color='#3498db', linestyle=':', linewidth=1.5, alpha=0.7, label=f'坏瓜中心={lda.center0:.3f}')
    ax.set_xlabel('投影值', fontsize=12)
    ax.set_title('LDA投影分布', fontsize=13)
    ax.set_yticks([])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('task1_watermelon_lda.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n图像已保存: task1_watermelon_lda.png")
    return acc


# ============================================================
# 任务2: 多数据集对比实验 + t-SNE可视化
# ============================================================

def task2_comparison():
    print("\n" + "=" * 60)
    print("任务2: 多数据集 — 逻辑回归 / 感知机 / LDA 对比 + t-SNE")
    print("=" * 60)
    
    datasets = {
        'Iris':          load_iris(),
        'Wine':          load_wine(),
        'Breast Cancer': load_breast_cancer(),
        'Digits':        load_digits(),
    }
    
    classifiers = {
        '逻辑回归':  LogisticRegression(max_iter=2000, random_state=42),
        '感知机':    Perceptron(max_iter=2000, random_state=42),
        'LDA':       LinearDiscriminantAnalysis(),
    }
    
    results = {}
    
    for ds_name, dataset in datasets.items():
        X, y = dataset.data, dataset.target
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        results[ds_name] = {}
        for clf_name, clf in classifiers.items():
            scores = cross_val_score(clf, X_scaled, y, cv=5, scoring='accuracy')
            results[ds_name][clf_name] = scores.mean()
            print(f"  {ds_name:15s} | {clf_name:6s} | 5折CV准确率: {scores.mean():.4f} ± {scores.std():.4f}")
    
    # ---- 结果对比柱状图 ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # 柱状图
    ax = axes[0]
    ds_names = list(results.keys())
    clf_names = list(classifiers.keys())
    x = np.arange(len(ds_names))
    width = 0.25
    colors_bar = ['#2ecc71', '#e67e22', '#9b59b6']
    
    for i, (clf_name, color) in enumerate(zip(clf_names, colors_bar)):
        vals = [results[ds][clf_name] for ds in ds_names]
        bars = ax.bar(x + i * width, vals, width, label=clf_name, color=color, alpha=0.85, edgecolor='white')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xticks(x + width)
    ax.set_xticklabels(ds_names, fontsize=11)
    ax.set_ylabel('5折交叉验证准确率', fontsize=11)
    ax.set_title('逻辑回归 / 感知机 / LDA 分类对比', fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    
    # 热力图
    ax = axes[1]
    mat = np.array([[results[ds][clf] for clf in clf_names] for ds in ds_names])
    im = ax.imshow(mat, cmap='YlGn', vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(clf_names)))
    ax.set_yticks(range(len(ds_names)))
    ax.set_xticklabels(clf_names, fontsize=11)
    ax.set_yticklabels(ds_names, fontsize=11)
    ax.set_title('准确率热力图', fontsize=12)
    for i in range(len(ds_names)):
        for j in range(len(clf_names)):
            ax.text(j, i, f'{mat[i, j]:.3f}', ha='center', va='center',
                    fontsize=11, color='black' if mat[i, j] < 0.85 else 'white')
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig('task2_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # ---- t-SNE 可视化 ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()
    
    palette = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
               '#1abc9c', '#e67e22', '#34495e', '#e91e63', '#00bcd4']
    
    for idx, (ds_name, dataset) in enumerate(datasets.items()):
        X, y = dataset.data, dataset.target
        X_scaled = StandardScaler().fit_transform(X)
        
        # t-SNE降至2D
        max_iter = 300 if ds_name == 'Digits' else 500
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=max_iter)
        X_2d = tsne.fit_transform(X_scaled)
        
        ax = axes[idx]
        for cls_idx, cls in enumerate(np.unique(y)):
            mask = y == cls
            label = dataset.target_names[cls] if hasattr(dataset, 'target_names') else str(cls)
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       c=palette[cls_idx % len(palette)], s=20, alpha=0.75,
                       label=label, edgecolors='none')
        
        ax.set_title(f't-SNE: {ds_name}  (n={len(y)}, {len(np.unique(y))}类)', fontsize=12)
        ax.set_xlabel('t-SNE 维度1', fontsize=10)
        ax.set_ylabel('t-SNE 维度2', fontsize=10)
        ax.legend(fontsize=7, ncol=2 if len(np.unique(y)) > 5 else 1,
                  loc='best', markerscale=1.5)
        ax.grid(True, alpha=0.2)
    
    plt.suptitle('各数据集 t-SNE 样本分布可视化', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('task2_tsne.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n图像已保存: task2_comparison.png, task2_tsne.png")
    return results


# ============================================================
# 主程序
# ============================================================

if __name__ == '__main__':
    acc1 = task1_watermelon()
    results2 = task2_comparison()
    
    print("\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)
    print(f"任务1 西瓜数据集LDA训练准确率: {acc1:.4f}")
    print("\n任务2 各数据集最优方法:")
    for ds, scores in results2.items():
        best_clf = max(scores, key=scores.get)
        print(f"  {ds:15s}: {best_clf} ({scores[best_clf]:.4f})")
