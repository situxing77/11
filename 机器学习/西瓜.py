"""
实验1：回归模型
包含：
1. 逻辑回归（对率回归）- 西瓜数据集3.0α
2. 在乳腺癌、糖尿病、纸币真假数据集上的分类（逻辑回归）
3. 感知机 vs Logistic回归 对比实验
"""
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
import warnings
 
warnings.filterwarnings('ignore')
# 修改字体设置，移除或替换不支持的字体（如 'Arial Unicode MS'）。建议使用系统已有的字体：
matplotlib.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
# 如果仍需更多字体选项，可以添加 'sans-serif' 或其他通用字体。
# 这将避免 findfont 警告。
matplotlib.rcParams['axes.unicode_minus'] = False
 
# ============================================================
# 第一部分：逻辑回归（对率回归）在西瓜数据集3.0α上
# ============================================================
 
print("=" * 60)
print("第一部分：对率回归 - 西瓜数据集3.0α")
print("=" * 60)
 
# 读取数据
watermelon = pd.read_csv('C:\\Users\\王\\Desktop\\机器学习\\西瓜数据集3.0a.csv')
print("\n数据集预览：")
print(watermelon)
 
X_wm = watermelon[['密度', '含糖率']].values
y_wm = (watermelon['好瓜'] == '是').astype(int).values
 
print(f"\n特征维度: {X_wm.shape}")
print(f"正例（好瓜）数量: {y_wm.sum()}, 负例数量: {len(y_wm) - y_wm.sum()}")
 
# ---- 手动实现牛顿法逻辑回归 ----
class LogisticRegressionNewton:
    """使用牛顿法（二阶优化）手动实现逻辑回归"""
    def __init__(self, max_iter=100, tol=1e-6):
        self.max_iter = max_iter
        self.tol = tol
        self.beta = None
 
    def sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
 
    def fit(self, X, y):
        n, d = X.shape
        # 添加偏置列
        X_aug = np.hstack([X, np.ones((n, 1))])
        self.beta = np.zeros(d + 1)
 
        for iteration in range(self.max_iter):
            p = self.sigmoid(X_aug @ self.beta)
            # 梯度
            grad = X_aug.T @ (p - y)
            # Hessian矩阵
            W = np.diag(p * (1 - p))
            H = X_aug.T @ W @ X_aug + 1e-6 * np.eye(d + 1)
            # 牛顿更新
            delta = np.linalg.solve(H, grad)
            self.beta -= delta
            if np.linalg.norm(delta) < self.tol:
                print(f"  牛顿法在第 {iteration+1} 次迭代收敛")
                break
        return self
 
    def predict_proba(self, X):
        n = X.shape[0]
        X_aug = np.hstack([X, np.ones((n, 1))])
        return self.sigmoid(X_aug @ self.beta)
 
    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
 
# 训练逻辑回归
lr_newton = LogisticRegressionNewton(max_iter=100)
lr_newton.fit(X_wm, y_wm)
 
y_pred_wm = lr_newton.predict(X_wm)
acc_wm = accuracy_score(y_wm, y_pred_wm)
 
print(f"\n【牛顿法逻辑回归结果】")
print(f"回归系数 β: {lr_newton.beta[:-1]}, 截距: {lr_newton.beta[-1]:.4f}")
print(f"训练集准确率: {acc_wm:.4f}")
print("\n分类报告：")
print(classification_report(y_wm, y_pred_wm, target_names=['坏瓜', '好瓜']))
 
# 可视化决策边界
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
 
# 左图：决策边界
ax = axes[0]
x1_range = np.linspace(X_wm[:, 0].min() - 0.05, X_wm[:, 0].max() + 0.05, 200)
x2_range = np.linspace(X_wm[:, 1].min() - 0.05, X_wm[:, 1].max() + 0.05, 200)
xx1, xx2 = np.meshgrid(x1_range, x2_range)
grid = np.c_[xx1.ravel(), xx2.ravel()]
proba_grid = lr_newton.predict_proba(grid).reshape(xx1.shape)
 
ax.contourf(xx1, xx2, proba_grid, levels=20, cmap='RdYlGn', alpha=0.6)
ax.contour(xx1, xx2, proba_grid, levels=[0.5], colors='black', linewidths=2)
 
colors = ['red' if label == 0 else 'green' for label in y_wm]
markers = ['x' if label == 0 else 'o' for label in y_wm]
for i in range(len(X_wm)):
    ax.scatter(X_wm[i, 0], X_wm[i, 1], c=colors[i], marker=markers[i],
               s=100, edgecolors='black', zorder=5)
 
from matplotlib.lines import Line2D
legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor='green',
                          markersize=10, label='好瓜'),
                   Line2D([0], [0], marker='x', color='red', markersize=10, label='坏瓜')]
ax.legend(handles=legend_elements, loc='upper right')
ax.set_xlabel('密度')
ax.set_ylabel('含糖率')
ax.set_title('西瓜数据集3.0α - 逻辑回归决策边界')
ax.grid(True, alpha=0.3)
 
# 右图：概率预测
ax2 = axes[1]
proba_pos = lr_newton.predict_proba(X_wm)
indices = np.arange(len(y_wm))
bar_colors = ['green' if y == 1 else 'red' for y in y_wm]
ax2.bar(indices, proba_pos, color=bar_colors, alpha=0.7, edgecolor='black')
ax2.axhline(y=0.5, color='blue', linestyle='--', linewidth=2, label='决策阈值=0.5')
ax2.set_xlabel('样本编号')
ax2.set_ylabel('预测为好瓜的概率')
ax2.set_title('各样本预测概率（绿=好瓜真实，红=坏瓜真实）')
ax2.legend()
ax2.set_xticks(indices)
ax2.set_xticklabels(watermelon['编号'].values, fontsize=8)
ax2.grid(True, alpha=0.3)
 
plt.tight_layout()
plt.savefig('C:\\Users\\王\\Desktop\\机器学习\\part1_watermelon_logistic.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n图像已保存：part1_watermelon_logistic.png")
 
 
# ============================================================
# 第二部分：在三个数据集上的逻辑回归分类
# ============================================================
 
print("\n" + "=" * 60)
print("第二部分：逻辑回归在三个数据集上的分类结果")
print("=" * 60)
 
def load_and_evaluate(name, df, feature_cols, target_col, pos_label=None):
    """通用数据集评估函数"""
    print(f"\n--- {name} ---")
    X = df[feature_cols].values
    y = df[target_col].values
    if pos_label is not None:
        y = (y == pos_label).astype(int)
    
    print(f"样本数: {len(y)}, 特征数: {X.shape[1]}")
    print(f"类别分布: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_s, y_train)
    
    y_pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    print(f"测试集准确率: {acc:.4f}")
    print(classification_report(y_test, y_pred))
    return acc, model, scaler, X_train_s, X_test_s, y_train, y_test
 
# 乳腺癌数据集
df_cancer = pd.read_csv('C:\\Users\\王\\Desktop\\机器学习\\data.csv')
df_cancer = df_cancer.drop(columns=['id', 'Unnamed: 32'], errors='ignore')
cancer_features = [c for c in df_cancer.columns if c != 'diagnosis']
acc_cancer, *_ = load_and_evaluate(
    "乳腺癌数据集 (Breast Cancer Wisconsin)",
    df_cancer, cancer_features, 'diagnosis', pos_label='M')
 
# 糖尿病数据集
df_diabetes = pd.read_csv('C:\\Users\\王\\Desktop\\机器学习\\diabetes.csv')
diabetes_features = [c for c in df_diabetes.columns if c != 'Outcome']
acc_diabetes, *_ = load_and_evaluate(
    "糖尿病数据集 (Pima Indians Diabetes)",
    df_diabetes, diabetes_features, 'Outcome')
 
# 纸币真假数据集
df_banknote = pd.read_csv('C:\\Users\\王\\Desktop\\机器学习\\BankNoteAuthentication.csv')
banknote_features = [c for c in df_banknote.columns if c != 'class']
acc_banknote, *_ = load_and_evaluate(
    "纸币真假数据集 (Banknote Authentication)",
    df_banknote, banknote_features, 'class')
 
 
# ============================================================
# 第三部分：感知机 vs Logistic回归 对比实验
# ============================================================
 
print("\n" + "=" * 60)
print("第三部分：感知机 vs Logistic回归 对比实验")
print("=" * 60)
 
datasets = {
    '乳腺癌': (df_cancer, cancer_features, 'diagnosis', 'M'),
    '糖尿病': (df_diabetes, diabetes_features, 'Outcome', None),
    '纸币真假': (df_banknote, banknote_features, 'class', None),
}
 
results = {}
 
for dname, (df, feats, target, pos) in datasets.items():
    X = df[feats].values
    y = df[target].values
    if pos is not None:
        y = (y == pos).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # 感知机
    perc = Perceptron(max_iter=1000, random_state=42, tol=1e-3)
    perc.fit(X_train_s, y_train)
    acc_perc = accuracy_score(y_test, perc.predict(X_test_s))
    
    # Logistic回归
    logit = LogisticRegression(max_iter=1000, random_state=42)
    logit.fit(X_train_s, y_train)
    acc_logit = accuracy_score(y_test, logit.predict(X_test_s))
    
    # 神经网络（MLP）
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    mlp.fit(X_train_s, y_train)
    acc_mlp = accuracy_score(y_test, mlp.predict(X_test_s))
    
    results[dname] = {
        '感知机': acc_perc,
        'Logistic回归': acc_logit,
        '神经网络(MLP)': acc_mlp,
    }
    
    print(f"\n{dname}:")
    print(f"  感知机准确率:     {acc_perc:.4f}")
    print(f"  Logistic回归准确率: {acc_logit:.4f}")
    print(f"  神经网络(MLP)准确率: {acc_mlp:.4f}")
 
# ============================================================
# 可视化对比结果
# ============================================================
 
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle('感知机 vs Logistic回归 vs 神经网络(MLP) 分类准确率对比', fontsize=14, fontweight='bold')
 
colors_bar = ['#4C72B0', '#DD8452', '#55A868']
model_names = ['感知机', 'Logistic回归', '神经网络(MLP)']
 
for idx, (dname, res) in enumerate(results.items()):
    ax = axes[idx]
    accs = [res[m] for m in model_names]
    bars = ax.bar(model_names, accs, color=colors_bar, edgecolor='black', alpha=0.85)
    
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylim(0.5, 1.05)
    ax.set_title(dname, fontsize=12, fontweight='bold')
    ax.set_ylabel('准确率')
    ax.set_xticklabels(model_names, rotation=15, ha='right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0.9, color='gray', linestyle=':', alpha=0.5)
 
plt.tight_layout()
plt.savefig('C:\\Users\\王\\Desktop\\机器学习\\part3_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
 
# ---- 汇总表格 ----
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')
 
table_data = [['数据集'] + model_names]
for dname, res in results.items():
    row = [dname] + [f"{res[m]:.4f}" for m in model_names]
    table_data.append(row)
 
table = ax.table(cellText=table_data[1:], colLabels=table_data[0],
                 cellLoc='center', loc='center',
                 colWidths=[0.22, 0.22, 0.22, 0.28])
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 2.0)
 
for j in range(4):
    table[0, j].set_facecolor('#2C4770')
    table[0, j].set_text_props(color='white', fontweight='bold')
 
for i in range(1, len(table_data)):
    for j in range(4):
        if i % 2 == 0:
            table[i, j].set_facecolor('#EEF2F7')
        # Highlight best result per row
        if j >= 1:
            accs_row = [results[table_data[i][0]][m] for m in model_names]
            if float(table_data[i][j]) == max(accs_row):
                table[i, j].set_facecolor('#90EE90')
 
ax.set_title('三种模型在三个数据集上的准确率汇总\n（绿色为最优结果）', fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('C:\\Users\\王\\Desktop\\机器学习\\part3_summary_table.png', dpi=150, bbox_inches='tight')
plt.close()
 
print("\n\n图像已保存：part3_model_comparison.png, part3_summary_table.png")
 
print("\n" + "=" * 60)
print("实验完成！")
print("=" * 60)
print(f"\n总结：")
print(f"  - 西瓜数据集逻辑回归准确率: {acc_wm:.4f}")
print(f"  - 乳腺癌逻辑回归准确率:     {acc_cancer:.4f}")
print(f"  - 糖尿病逻辑回归准确率:     {acc_diabetes:.4f}")
print(f"  - 纸币真假逻辑回归准确率:   {acc_banknote:.4f}")