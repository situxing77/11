import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. 数据处理模块
# ============================================================================

class DataProcessor:
    """数据处理类 - 数据归一化和白化"""
    
    def __init__(self):
        self.scaler = StandardScaler()
    
    def normalize(self, X):
        """数据归一化处理（白化）"""
        return self.scaler.fit_transform(X)
    
    def normalize_test(self, X):
        """对测试数据进行归一化"""
        return self.scaler.transform(X)


# ============================================================================
# 2. BP 神经网络（MLP）实现
# ============================================================================

class NeuralNetwork:
    """多层感知器 (MLP) - BP 神经网络实现"""
    
    def __init__(self, layer_sizes, activation='relu', learning_rate=0.01):
        """
        初始化神经网络
        
        参数：
        - layer_sizes: 列表，每层神经元个数，如 [4, 16, 8, 3]
        - activation: 激活函数类型 'relu', 'sigmoid', 'tanh'
        - learning_rate: 学习率
        """
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.learning_rate = learning_rate
        self.num_layers = len(layer_sizes)
        
        # 初始化权重和偏置
        self.weights = []
        self.biases = []
        self.init_parameters()
        
        # 记录训练过程
        self.train_losses = []
        self.test_accuracies = []
    
    def init_parameters(self):
        """使用 Xavier 初始化权重"""
        for i in range(self.num_layers - 1):
            w = np.random.randn(self.layer_sizes[i], self.layer_sizes[i+1]) * \
                np.sqrt(2.0 / self.layer_sizes[i])
            b = np.zeros((1, self.layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def activation_func(self, z):
        """激活函数"""
        if self.activation == 'relu':
            return np.maximum(0, z)
        elif self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        elif self.activation == 'tanh':
            return np.tanh(z)
    
    def activation_derivative(self, z):
        """激活函数的导数"""
        if self.activation == 'relu':
            return (z > 0).astype(float)
        elif self.activation == 'sigmoid':
            s = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
            return s * (1 - s)
        elif self.activation == 'tanh':
            return 1 - np.tanh(z) ** 2
    
    def forward_propagation(self, X):
        """
        前向传播
        返回所有层的激活值和未激活值
        """
        self.Z = [None]  # Z[0] 不使用
        self.A = [X]     # A[0] 是输入
        
        for i in range(self.num_layers - 1):
            z = np.dot(self.A[i], self.weights[i]) + self.biases[i]
            self.Z.append(z)
            
            if i == self.num_layers - 2:  # 输出层使用softmax
                a = self.softmax(z)
            else:  # 隐藏层使用指定的激活函数
                a = self.activation_func(z)
            
            self.A.append(a)
        
        return self.A[-1]
    
    def softmax(self, z):
        """Softmax 激活函数（用于输出层）"""
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def backward_propagation(self, X, y):
        """
        反向传播算法
        计算每层的梯度
        """
        m = X.shape[0]
        
        # 输出层误差
        dz = self.A[-1] - y
        
        gradients_w = []
        gradients_b = []
        
        # 从输出层向前反向传播
        for i in range(self.num_layers - 2, -1, -1):
            dw = np.dot(self.A[i].T, dz) / m
            db = np.sum(dz, axis=0, keepdims=True) / m
            
            gradients_w.insert(0, dw)
            gradients_b.insert(0, db)
            
            if i > 0:
                dz = np.dot(dz, self.weights[i].T) * \
                     self.activation_derivative(self.Z[i])
        
        return gradients_w, gradients_b
    
    def update_parameters(self, gradients_w, gradients_b, optimizer='sgd', **kwargs):
        """
        参数更新
        支持 SGD 和 Adam 优化器
        """
        if optimizer == 'sgd':
            for i in range(len(self.weights)):
                self.weights[i] -= self.learning_rate * gradients_w[i]
                self.biases[i] -= self.learning_rate * gradients_b[i]
        
        elif optimizer == 'adam':
            if not hasattr(self, 'm_w'):
                self.m_w = [np.zeros_like(w) for w in self.weights]
                self.m_b = [np.zeros_like(b) for b in self.biases]
                self.v_w = [np.zeros_like(w) for w in self.weights]
                self.v_b = [np.zeros_like(b) for b in self.biases]
                self.t = 0
            
            beta1 = kwargs.get('beta1', 0.9)
            beta2 = kwargs.get('beta2', 0.999)
            epsilon = kwargs.get('epsilon', 1e-8)
            
            self.t += 1
            
            for i in range(len(self.weights)):
                self.m_w[i] = beta1 * self.m_w[i] + (1 - beta1) * gradients_w[i]
                self.v_w[i] = beta2 * self.v_w[i] + (1 - beta2) * (gradients_w[i] ** 2)
                
                m_w_hat = self.m_w[i] / (1 - beta1 ** self.t)
                v_w_hat = self.v_w[i] / (1 - beta2 ** self.t)
                
                self.weights[i] -= self.learning_rate * m_w_hat / (np.sqrt(v_w_hat) + epsilon)
                
                self.m_b[i] = beta1 * self.m_b[i] + (1 - beta1) * gradients_b[i]
                self.v_b[i] = beta2 * self.v_b[i] + (1 - beta2) * (gradients_b[i] ** 2)
                
                m_b_hat = self.m_b[i] / (1 - beta1 ** self.t)
                v_b_hat = self.v_b[i] / (1 - beta2 ** self.t)
                
                self.biases[i] -= self.learning_rate * m_b_hat / (np.sqrt(v_b_hat) + epsilon)
    
    def compute_loss(self, y_pred, y):
        """交叉熵损失函数"""
        m = y.shape[0]
        loss = -np.sum(y * np.log(y_pred + 1e-10)) / m
        return loss
    
    def train(self, X_train, y_train, X_test, y_test, epochs=100, batch_size=32, 
              optimizer='sgd', verbose=True):
        """
        训练模型
        
        参数：
        - X_train, y_train: 训练数据和标签（y需要是one-hot编码）
        - X_test, y_test: 测试数据和标签
        - epochs: 训练轮数
        - batch_size: 批量大小
        - optimizer: 优化器类型 'sgd' 或 'adam'
        - verbose: 是否打印进度
        """
        num_samples = X_train.shape[0]
        
        for epoch in range(epochs):
            # 打乱数据
            indices = np.random.permutation(num_samples)
            X_train_shuffled = X_train[indices]
            y_train_shuffled = y_train[indices]
            
            # 批量训练
            for i in range(0, num_samples, batch_size):
                X_batch = X_train_shuffled[i:i+batch_size]
                y_batch = y_train_shuffled[i:i+batch_size]
                
                # 前向传播
                y_pred = self.forward_propagation(X_batch)
                
                # 反向传播
                gradients_w, gradients_b = self.backward_propagation(X_batch, y_batch)
                
                # 参数更新
                self.update_parameters(gradients_w, gradients_b, optimizer=optimizer)
            
            # 计算训练损失
            y_pred_train = self.forward_propagation(X_train)
            loss = self.compute_loss(y_pred_train, y_train)
            self.train_losses.append(loss)
            
            # 计算测试精度
            y_pred_test = self.forward_propagation(X_test)
            accuracy = self.evaluate(y_pred_test, y_test)
            self.test_accuracies.append(accuracy)
            
            if verbose and (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")
    
    def predict(self, X):
        """预测"""
        y_pred = self.forward_propagation(X)
        return np.argmax(y_pred, axis=1)
    
    def evaluate(self, y_pred, y_true):
        """
        计算精度
        
        参数：
        - y_pred: 模型输出（概率值）
        - y_true: 真实标签（one-hot编码）
        """
        predictions = np.argmax(y_pred, axis=1)
        true_labels = np.argmax(y_true, axis=1)
        accuracy = np.mean(predictions == true_labels)
        return accuracy


# ============================================================================
# 3. 实验主程序
# ============================================================================

def run_experiment():
    """运行完整的实验"""
    
    print("=" * 70)
    print("BP 神经网络（MLP）实验 - 深度学习模型优化")
    print("=" * 70)
    
    # ========== 步骤 1：加载和预处理数据 ==========
    print("\n[步骤 1] 加载和预处理数据...")
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # 转换为 one-hot 编码
    y_onehot = np.zeros((y.shape[0], 3))
    for i in range(y.shape[0]):
        y_onehot[i, y[i]] = 1
    
    # 数据分割
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_onehot, test_size=0.2, random_state=42
    )
    
    # 数据归一化（白化）
    processor = DataProcessor()
    X_train = processor.normalize(X_train)
    X_test = processor.normalize_test(X_test)
    
    print(f"✓ 训练集大小: {X_train.shape}")
    print(f"✓ 测试集大小: {X_test.shape}")
    print(f"✓ 数据已白化/归一化")
    
    # ========== 步骤 2：对比不同的激活函数 ==========
    print("\n[步骤 2] 对比不同的激活函数（ReLU、Sigmoid、Tanh）...")
    activations = ['relu', 'sigmoid', 'tanh']
    results = {}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for activation in activations:
        print(f"\n  正在使用 {activation.upper()} 激活函数训练...")
        
        nn = NeuralNetwork(
            layer_sizes=[4, 16, 8, 3],
            activation=activation,
            learning_rate=0.01
        )
        
        nn.train(X_train, y_train, X_test, y_test, epochs=200, 
                batch_size=10, optimizer='sgd', verbose=False)
        
        results[activation] = {
            'losses': nn.train_losses,
            'accuracies': nn.test_accuracies,
            'final_accuracy': nn.test_accuracies[-1]
        }
        
        print(f"  ✓ 最终测试精度: {results[activation]['final_accuracy']:.4f}")
    
    # 绘制激活函数对比结果
    for activation in activations:
        axes[0].plot(results[activation]['losses'], label=activation.upper(), linewidth=2)
        axes[1].plot(results[activation]['accuracies'], label=activation.upper(), linewidth=2)
    
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('不同激活函数的损失曲线对比', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Test Accuracy', fontsize=12)
    axes[1].set_title('不同激活函数的精度对比', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('01_activation_comparison.png', dpi=150, bbox_inches='tight')
    print("\n  ✓ 图表已保存: 01_activation_comparison.png")
    plt.show()
    
    # ========== 步骤 3：对比不同的优化器 ==========
    print("\n[步骤 3] 对比不同的优化器（SGD vs Adam）...")
    optimizers = ['sgd', 'adam']
    optimizer_results = {}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for optimizer in optimizers:
        print(f"\n  正在使用 {optimizer.upper()} 优化器训练...")
        
        nn = NeuralNetwork(
            layer_sizes=[4, 16, 8, 3],
            activation='relu',
            learning_rate=0.01
        )
        
        nn.train(X_train, y_train, X_test, y_test, epochs=200, 
                batch_size=10, optimizer=optimizer, verbose=False)
        
        optimizer_results[optimizer] = {
            'losses': nn.train_losses,
            'accuracies': nn.test_accuracies,
            'final_accuracy': nn.test_accuracies[-1]
        }
        
        print(f"  最终测试精度: {optimizer_results[optimizer]['final_accuracy']:.4f}")
    
    for optimizer in optimizers:
        axes[0].plot(optimizer_results[optimizer]['losses'], 
                    label=optimizer.upper(), linewidth=2)
        axes[1].plot(optimizer_results[optimizer]['accuracies'], 
                    label=optimizer.upper(), linewidth=2)
    
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('不同优化器的损失曲线对比', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Test Accuracy', fontsize=12)
    axes[1].set_title('不同优化器的精度对比', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('02_optimizer_comparison.png', dpi=150, bbox_inches='tight')
    print("\n  ✓ 图表已保存: 02_optimizer_comparison.png")
    plt.show()

    print("\n实验完成！")

if __name__ == '__main__':
    run_experiment()

