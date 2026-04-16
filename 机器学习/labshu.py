"""
决策树实验 - 完整实现
实验内容：
1. ID3 vs CART 在 Iris 数据集对比
2. 决策树 vs 逻辑回归/感知机/LDA 多指标对比
3. Iris / Wine / Digits 多数据集对比
4. CART 回归树在 California Housing（含剪枝与可视化）
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

from sklearn.datasets import load_iris, load_digits, load_wine
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, mean_squared_error, r2_score)
from sklearn.preprocessing import label_binarize, StandardScaler

COLORS = ['#2196F3','#FF5722','#4CAF50','#9C27B0','#FF9800','#00BCD4']
OUT = OUT_DIR + os.sep

# ── 工具函数 ───────────────────────────────────────────────
def dark_ax(ax):
    ax.set_facecolor('#161B22')
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#30363D')

def save(fig, name):
    fig.savefig(OUT + name, dpi=150, bbox_inches='tight', facecolor='#0D1117')
    plt.close(fig)
    print(f'  → 图表已保存：{name}')

def metrics(model, Xtr, ytr, Xte, yte):
    """计算 Acc / Prec / Rec / F1 / AUC / CV 五折均值"""
    yp   = model.predict(Xte)
    cv   = cross_val_score(model, Xtr, ytr, cv=5).mean()
    prob = model.predict_proba(Xte) if hasattr(model, 'predict_proba') else None
    auc  = roc_auc_score(label_binarize(yte, classes=np.unique(yte)), prob,
                         multi_class='ovr', average='macro') if prob is not None else np.nan
    return dict(Accuracy=accuracy_score(yte,yp),
                Precision=precision_score(yte,yp,average='macro'),
                Recall=recall_score(yte,yp,average='macro'),
                F1=f1_score(yte,yp,average='macro'),
                AUC=auc, CV=cv)

# ============================================================
# 任务 1：ID3 vs CART on Iris
# ============================================================
print("\n" + "="*60)
print("任务1：ID3 vs CART 在 Iris 数据集上的对比")
print("="*60)

iris = load_iris()
X, y = iris.data, iris.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# ID3 使用信息增益（entropy），CART 使用基尼系数（gini）
id3  = DecisionTreeClassifier(criterion='entropy', random_state=42).fit(Xtr, ytr)
cart = DecisionTreeClassifier(criterion='gini',    random_state=42).fit(Xtr, ytr)

m_id3  = metrics(id3,  Xtr, ytr, Xte, yte)
m_cart = metrics(cart, Xtr, ytr, Xte, yte)
m_id3['Depth']  = id3.get_depth();  m_id3['Leaves']  = id3.get_n_leaves()
m_cart['Depth'] = cart.get_depth(); m_cart['Leaves'] = cart.get_n_leaves()
print(pd.DataFrame({'ID3(entropy)': m_id3, 'CART(gini)': m_cart}).to_string(float_format='%.4f'))

fig, axes = plt.subplots(1, 3, figsize=(20, 5)); fig.patch.set_facecolor('#0D1117')

# 指标柱状图
ax = axes[0]; dark_ax(ax)
mkeys = ['Accuracy','Precision','Recall','F1']
v1, v2 = [m_id3[k] for k in mkeys], [m_cart[k] for k in mkeys]
x = np.arange(4)
ax.bar(x-.18, v1, .35, label='ID3',  color=COLORS[0], alpha=.85)
ax.bar(x+.18, v2, .35, label='CART', color=COLORS[1], alpha=.85)
ax.set_xticks(x); ax.set_xticklabels(mkeys, color='white', rotation=10)
ax.set_ylim(.8, 1.05); ax.legend(facecolor='#1C2128', labelcolor='white')
ax.set_title('ID3 vs CART — Classification Metrics', color='white', fontweight='bold')
for i,(a,b) in enumerate(zip(v1,v2)):
    ax.text(i-.18, a+.003, f'{a:.3f}', ha='center', color='white', fontsize=8)
    ax.text(i+.18, b+.003, f'{b:.3f}', ha='center', color='white', fontsize=8)

# 决策树可视化
for ax, tree, title in zip(axes[1:], [id3, cart], ['ID3 Decision Tree','CART Decision Tree']):
    ax.set_facecolor('#161B22')
    plot_tree(tree, feature_names=iris.feature_names, class_names=iris.target_names,
              filled=True, ax=ax, fontsize=7)
    ax.set_title(title, color='white', fontweight='bold')

fig.suptitle('Task 1: ID3 vs CART on Iris Dataset', color='white', fontsize=13, fontweight='bold')
save(fig, 'task1_id3_vs_cart.png')

# ============================================================
# 任务 2：决策树 vs 逻辑回归 / 感知机 / LDA（Iris）
# ============================================================
print("\n" + "="*60)
print("任务2：决策树 vs 逻辑回归 / 感知机 / LDA（Iris）")
print("="*60)

# 线性模型需要标准化，决策树不需要
scaler = StandardScaler()
Xtr_s, Xte_s = scaler.fit_transform(Xtr), scaler.transform(Xte)

models = {
    'Decision Tree(CART)': (DecisionTreeClassifier(random_state=42), Xtr,   Xte),
    'LogisticRegression':  (LogisticRegression(max_iter=1000),        Xtr_s, Xte_s),
    'Perceptron':          (Perceptron(max_iter=1000),                 Xtr_s, Xte_s),
    'LDA':                 (LinearDiscriminantAnalysis(),              Xtr_s, Xte_s),
}
results = {n: metrics(m.fit(Xtr2,ytr), Xtr2, ytr, Xte2, yte)
           for n,(m,Xtr2,Xte2) in models.items()}
print(pd.DataFrame(results).T.to_string(float_format='%.4f'))

fig, axes = plt.subplots(1, 2, figsize=(14, 5)); fig.patch.set_facecolor('#0D1117')

# 多指标对比
ax = axes[0]; dark_ax(ax)
mkeys2 = ['Accuracy','Precision','Recall','F1','AUC']
x = np.arange(len(mkeys2)); w = .18
for i,(name,row) in enumerate(results.items()):
    ax.bar(x+i*w-(len(results)-1)*w/2,
           [row[k] if not np.isnan(row[k]) else 0 for k in mkeys2],
           w, label=name, color=COLORS[i], alpha=.85)
ax.set_xticks(x); ax.set_xticklabels(mkeys2, color='white')
ax.set_ylim(.6, 1.12); ax.legend(facecolor='#1C2128', labelcolor='white', fontsize=7)
ax.set_title('Multi-Metric Comparison (Iris)', color='white', fontweight='bold')

# 5折交叉验证均值
ax = axes[1]; dark_ax(ax)
cv_vals = [r['CV'] for r in results.values()]
bars = ax.bar(range(len(results)), cv_vals, color=COLORS[:len(results)], alpha=.85)
ax.set_xticks(range(len(results)))
ax.set_xticklabels([n.replace('Decision Tree','DT') for n in results], color='white', fontsize=8)
ax.set_ylim(.8, 1.05); ax.set_title('5-Fold CV Accuracy', color='white', fontweight='bold')
for b,v in zip(bars, cv_vals):
    ax.text(b.get_x()+b.get_width()/2, v+.003, f'{v:.3f}', ha='center', color='white', fontsize=9)

fig.suptitle('Task 2: Decision Tree vs LogReg / Perceptron / LDA',
             color='white', fontsize=13, fontweight='bold')
save(fig, 'task2_classifier_comparison.png')

# ============================================================
# 任务 3：多数据集（Iris、Wine、Digits）对比
# ============================================================
print("\n" + "="*60)
print("任务3：Iris、Wine、Digits 数据集对比实验")
print("="*60)

datasets = {'Iris': load_iris(), 'Wine': load_wine(), 'Digits': load_digits()}
fig, axes = plt.subplots(1, 3, figsize=(18, 5)); fig.patch.set_facecolor('#0D1117')

for ax, (dname, data) in zip(axes, datasets.items()):
    dark_ax(ax)
    X2, y2 = data.data, data.target
    Xtr2,Xte2,ytr2,yte2 = train_test_split(X2,y2,test_size=0.3,random_state=42,stratify=y2)
    Xs = StandardScaler().fit(Xtr2).transform  # 用于线性模型的标准化

    mods = {
        'DT-CART': (DecisionTreeClassifier(random_state=42),                   Xtr2,     Xte2),
        'DT-ID3':  (DecisionTreeClassifier(criterion='entropy',random_state=42),Xtr2,     Xte2),
        'LogReg':  (LogisticRegression(max_iter=2000),                          Xs(Xtr2), Xs(Xte2)),
        'Percep':  (Perceptron(max_iter=2000),                                  Xs(Xtr2), Xs(Xte2)),
        'LDA':     (LinearDiscriminantAnalysis(),                               Xs(Xtr2), Xs(Xte2)),
    }
    accs = [accuracy_score(yte2, m.fit(Xtr3,ytr2).predict(Xte3)) for _,(m,Xtr3,Xte3) in mods.items()]
    f1s  = [f1_score(yte2, m.predict(Xte3), average='macro')      for _,(m,Xtr3,Xte3) in mods.items()]

    for mname,acc,f1 in zip(mods.keys(), accs, f1s):
        print(f'  {dname:8s} | {mname:10s} | Acc={acc:.4f} | F1={f1:.4f}')

    x3 = np.arange(len(mods))
    ax.bar(x3-.18, accs, .35, label='Accuracy', color=COLORS[0], alpha=.85)
    ax.bar(x3+.18, f1s,  .35, label='F1 macro', color=COLORS[1], alpha=.85)
    ax.set_xticks(x3); ax.set_xticklabels(mods.keys(), rotation=15, ha='right', color='white', fontsize=8)
    ax.set_ylim(0, 1.15); ax.set_title(f'{dname} Dataset', color='white', fontweight='bold')
    ax.legend(facecolor='#1C2128', labelcolor='white', fontsize=8)
    for i,(a,f) in enumerate(zip(accs,f1s)):
        ax.text(i-.18, a+.01, f'{a:.2f}', ha='center', color='white', fontsize=7)
        ax.text(i+.18, f+.01, f'{f:.2f}', ha='center', color='white', fontsize=7)

fig.suptitle('Task 3: Multi-Dataset Comparison (Iris / Wine / Digits)',
             color='white', fontsize=13, fontweight='bold')
save(fig, 'task3_multi_dataset.png')

# ============================================================
# 任务 4：CART 回归树 on California Housing（含剪枝与可视化）
# ============================================================
print("\n" + "="*60)
print("任务4：CART 回归树 on California Housing（剪枝对比）")
print("="*60)

df = pd.read_csv(os.path.join(BASE_DIR, 'california_housing.csv'))
y4 = df['median_house_value'].values / 100000   # 单位：十万美元
X4 = df.drop(columns=['median_house_value']).values
feat_names = list(df.drop(columns=['median_house_value']).columns)
Xtr4,Xte4,ytr4,yte4 = train_test_split(X4, y4, test_size=0.2, random_state=42)

# 4a. 不同最大深度的 Train/Test R² 对比（观察过拟合趋势）
depths = [2, 4, 6, 8, 10, None]
tr_r2, te_r2 = [], []
for d in depths:
    reg = DecisionTreeRegressor(max_depth=d, random_state=42).fit(Xtr4, ytr4)
    tr_r2.append(r2_score(ytr4, reg.predict(Xtr4)))
    te_r2.append(r2_score(yte4, reg.predict(Xte4)))
    print(f'  depth={str(d):4s} | Train MSE={mean_squared_error(ytr4,reg.predict(Xtr4)):.4f}'
          f' | Test MSE={mean_squared_error(yte4,reg.predict(Xte4)):.4f}'
          f' | Train R²={tr_r2[-1]:.4f} | Test R²={te_r2[-1]:.4f}')

# 4b. 代价复杂度剪枝（ccp_alpha）——自动搜索最优剪枝强度
path   = DecisionTreeRegressor(random_state=42).fit(Xtr4,ytr4).cost_complexity_pruning_path(Xtr4,ytr4)
alphas = path.ccp_alphas[::max(1, len(path.ccp_alphas)//30)]
te_mse_a = [mean_squared_error(yte4, DecisionTreeRegressor(ccp_alpha=a, random_state=42)
                                .fit(Xtr4,ytr4).predict(Xte4)) for a in alphas]
best_a = alphas[np.argmin(te_mse_a)]
print(f'\n  最优 ccp_alpha = {best_a:.6f}  (Test MSE={min(te_mse_a):.4f})')

# 剪枝前后的树（用于可视化对比）
tree_full   = DecisionTreeRegressor(max_depth=6, random_state=42).fit(Xtr4, ytr4)
tree_pruned = DecisionTreeRegressor(max_depth=4, ccp_alpha=best_a, random_state=42).fit(Xtr4, ytr4)

fig, axes = plt.subplots(2, 2, figsize=(18, 12)); fig.patch.set_facecolor('#0D1117')
dlabels = [str(d) if d else 'None' for d in depths]

# R² 随深度变化曲线
ax = axes[0,0]; dark_ax(ax)
ax.plot(dlabels, tr_r2, 'o-', color=COLORS[0], label='Train R²', lw=2)
ax.plot(dlabels, te_r2, 's-', color=COLORS[1], label='Test R²',  lw=2)
ax.set_xlabel('Max Depth', color='white'); ax.set_ylabel('R²', color='white')
ax.set_title('R² vs Max Depth', color='white', fontweight='bold')
ax.legend(facecolor='#1C2128', labelcolor='white')

# ccp_alpha 剪枝曲线
ax = axes[0,1]; dark_ax(ax)
ax.plot(alphas, te_mse_a, 'o-', color=COLORS[2], lw=2, ms=4)
ax.axvline(best_a, color=COLORS[1], ls='--', lw=1.5, label=f'best α={best_a:.5f}')
ax.set_xlabel('ccp_alpha', color='white'); ax.set_ylabel('Test MSE', color='white')
ax.set_title('Cost-Complexity Pruning: Test MSE vs α', color='white', fontweight='bold')
ax.legend(facecolor='#1C2128', labelcolor='white')

# 剪枝前后决策树可视化
for ax, tree, title in zip(axes[1], [tree_full, tree_pruned],
    [f'Unpruned Tree (max_depth=6, leaves={tree_full.get_n_leaves()})',
     f'Pruned Tree (ccp_alpha={best_a:.5f}, leaves={tree_pruned.get_n_leaves()})']):
    ax.set_facecolor('#161B22')
    plot_tree(tree, feature_names=feat_names, filled=True, ax=ax, fontsize=6, max_depth=3)
    ax.set_title(title, color='white', fontweight='bold')

fig.suptitle('Task 4: CART Regression Tree on California Housing — Pruning Analysis',
             color='white', fontsize=13, fontweight='bold')
save(fig, 'task4_regression_tree.png')

print("\n✅ 所有任务完成！输出文件：")
for f in ['task1_id3_vs_cart.png','task2_classifier_comparison.png',
          'task3_multi_dataset.png','task4_regression_tree.png']:
    print(f'   {OUT}{f}')
