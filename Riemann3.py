import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time


# ==================== 模型定义 ====================

class ConvNet(nn.Module):
    """实用的CNN模型（适合MNIST）"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


class SimpleMLP(nn.Module):
    """简单的MLP（更容易分析）"""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# ==================== Natural Gradient优化器（实用版） ====================

class KFACOptimizer:
    """
    KFAC (Kronecker-Factored Approximate Curvature) 优化器

    论文: "Optimizing Neural Networks with Kronecker-factored Approximate Curvature"

    核心思想：
    - Fisher信息矩阵可以近似为Kronecker积：F ≈ A ⊗ G
    - A: 激活的协方差矩阵
    - G: 梯度的协方差矩阵
    """

    def __init__(self, model, lr=0.01, damping=0.001,
                 update_freq=10, alpha=0.95):
        self.model = model
        self.lr = lr
        self.damping = damping
        self.update_freq = update_freq  # 多少步更新一次统计量
        self.alpha = alpha  # EMA系数

        self.steps = 0

        # 为每一层存储统计量
        self.m_aa = {}  # 激活的协方差
        self.m_gg = {}  # 梯度的协方差

        # 注册hook来收集激活和梯度
        self._register_hooks()

    def _register_hooks(self):
        """注册前向和反向hook"""
        self.handles = []

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                # 前向hook：收集激活
                def forward_hook(mod, input, output, name=name):
                    if self.model.training:
                        a = input[0].data
                        # 添加bias项
                        if len(a.shape) == 2:
                            a = torch.cat([a, torch.ones(a.size(0), 1, device=a.device)], dim=1)

                        # 计算激活的协方差
                        aa = torch.mm(a.t(), a) / a.size(0)

                        if name not in self.m_aa:
                            self.m_aa[name] = aa
                        else:
                            self.m_aa[name] = self.alpha * self.m_aa[name] + (1 - self.alpha) * aa

                # 反向hook：收集梯度
                def backward_hook(mod, grad_input, grad_output, name=name):
                    g = grad_output[0].data

                    # 计算梯度的协方差
                    gg = torch.mm(g.t(), g) / g.size(0)

                    if name not in self.m_gg:
                        self.m_gg[name] = gg
                    else:
                        self.m_gg[name] = self.alpha * self.m_gg[name] + (1 - self.alpha) * gg

                self.handles.append(module.register_forward_hook(forward_hook))
                self.handles.append(module.register_full_backward_hook(backward_hook))

    def step(self):
        """执行一步优化"""
        self.steps += 1

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and name in self.m_aa and name in self.m_gg:
                # 获取参数和梯度
                weight = module.weight.data
                grad = module.weight.grad.data

                if module.bias is not None:
                    bias = module.bias.data
                    bias_grad = module.bias.grad.data
                    # 合并weight和bias
                    param = torch.cat([weight, bias.unsqueeze(1)], dim=1)
                    grad_full = torch.cat([grad, bias_grad.unsqueeze(1)], dim=1)
                else:
                    param = weight
                    grad_full = grad

                # 获取统计量
                aa = self.m_aa[name]
                gg = self.m_gg[name]

                # 添加damping
                aa_inv = torch.inverse(aa + self.damping * torch.eye(aa.size(0), device=aa.device))
                gg_inv = torch.inverse(gg + self.damping * torch.eye(gg.size(0), device=gg.device))

                # 计算预条件梯度：G^{-1} @ grad @ A^{-1}
                precond_grad = torch.mm(torch.mm(gg_inv, grad_full), aa_inv)

                # 更新参数
                if module.bias is not None:
                    module.weight.data -= self.lr * precond_grad[:, :-1]
                    module.bias.data -= self.lr * precond_grad[:, -1]
                else:
                    module.weight.data -= self.lr * precond_grad

    def zero_grad(self):
        self.model.zero_grad()

    def __del__(self):
        """清理hooks"""
        for handle in self.handles:
            handle.remove()


class DiagonalNaturalGradient:
    """
    对角Natural Gradient（更简单、更快）
    类似Adam但使用Fisher信息矩阵的对角近似
    """

    def __init__(self, model, lr=0.01, damping=0.001, alpha=0.95):
        self.model = model
        self.lr = lr
        self.damping = damping
        self.alpha = alpha

        # 存储每个参数的梯度平方EMA
        self.v = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.v[name] = torch.zeros_like(param)

    def step(self):
        """执行一步优化"""
        for name, param in self.model.named_parameters():
            if param.grad is None:
                continue

            grad = param.grad.data

            # 更新梯度平方的EMA（对角Fisher近似）
            self.v[name] = self.alpha * self.v[name] + (1 - self.alpha) * grad ** 2

            # 预条件梯度
            precond_grad = grad / (torch.sqrt(self.v[name]) + self.damping)

            # 更新参数
            param.data -= self.lr * precond_grad

    def zero_grad(self):
        self.model.zero_grad()


# ==================== 训练函数 ====================

def train_epoch(model, device, train_loader, optimizer, criterion, optimizer_type):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        # 前向传播
        output = model(data)
        loss = criterion(output, target)

        # 反向传播
        if optimizer_type in ['kfac', 'diagonal_ng']:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 统计
        total_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)

    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total

    return avg_loss, accuracy


def test(model, device, test_loader, criterion):
    """测试"""
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader)
    accuracy = 100. * correct / len(test_loader.dataset)

    return test_loss, accuracy


def train_model(model_class, optimizer_type, device, train_loader, test_loader,
                n_epochs=10, lr=0.01, verbose=True):
    """完整的训练流程"""

    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()

    # 创建优化器
    if optimizer_type == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_type == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_type == 'kfac':
        optimizer = KFACOptimizer(model, lr=lr, damping=0.001)
    elif optimizer_type == 'diagonal_ng':
        optimizer = DiagonalNaturalGradient(model, lr=lr, damping=0.001)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")

    # 训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': [],
        'epoch_time': []
    }

    for epoch in range(n_epochs):
        start_time = time.time()

        # 训练
        train_loss, train_acc = train_epoch(
            model, device, train_loader, optimizer, criterion, optimizer_type
        )

        # 测试
        test_loss, test_acc = test(model, device, test_loader, criterion)

        epoch_time = time.time() - start_time

        # 记录
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['epoch_time'].append(epoch_time)

        if verbose:
            print(f'Epoch {epoch + 1}/{n_epochs}: '
                  f'Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, '
                  f'Test Loss={test_loss:.4f}, Test Acc={test_acc:.2f}%, '
                  f'Time={epoch_time:.2f}s')

    return model, history


# ==================== 主实验 ====================

def main():
    print("=" * 70)
    print("Natural Gradient在MNIST上的实验")
    print("=" * 70)

    # 设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n使用设备: {device}")

    # 加载MNIST数据
    print("\n加载MNIST数据集...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")

    # 实验配置
    optimizers = ['sgd', 'adam', 'diagonal_ng']
    optimizer_names = ['SGD+Momentum', 'Adam', 'Diagonal Natural Gradient']

    results = {}

    print("\n" + "=" * 70)
    print("开始训练...")
    print("=" * 70)

    for opt_type, opt_name in zip(optimizers, optimizer_names):
        print(f"\n【{opt_name}】")
        print("-" * 70)

        torch.manual_seed(42)
        model, history = train_model(
            SimpleMLP,
            opt_type,
            device,
            train_loader,
            test_loader,
            n_epochs=20,
            lr=0.01,
            verbose=True
        )

        results[opt_name] = {
            'model': model,
            'history': history
        }

    # ==================== 可视化结果 ====================

    print("\n生成对比图表...")

    fig = plt.figure(figsize=(16, 10))

    colors = ['#FF6B6B', '#4ECDC4', '#95E1D3']

    # 1. 训练损失
    ax1 = plt.subplot(2, 3, 1)
    for (name, color) in zip(optimizer_names, colors):
        losses = results[name]['history']['train_loss']
        ax1.plot(losses, color=color, label=name, linewidth=2, alpha=0.8)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # 2. 测试损失
    ax2 = plt.subplot(2, 3, 2)
    for (name, color) in zip(optimizer_names, colors):
        losses = results[name]['history']['test_loss']
        ax2.plot(losses, color=color, label=name, linewidth=2, alpha=0.8)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Test Loss', fontsize=12)
    ax2.set_title('Test Loss', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    # 3. 训练准确率
    ax3 = plt.subplot(2, 3, 3)
    for (name, color) in zip(optimizer_names, colors):
        accs = results[name]['history']['train_acc']
        ax3.plot(accs, color=color, label=name, linewidth=2, alpha=0.8)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Training Accuracy (%)', fontsize=12)
    ax3.set_title('Training Accuracy', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([85, 100])

    # 4. 测试准确率
    ax4 = plt.subplot(2, 3, 4)
    for (name, color) in zip(optimizer_names, colors):
        accs = results[name]['history']['test_acc']
        ax4.plot(accs, color=color, label=name, linewidth=2, alpha=0.8)
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax4.set_title('Test Accuracy', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([85, 100])

    # 5. 每个epoch的时间
    ax5 = plt.subplot(2, 3, 5)
    for (name, color) in zip(optimizer_names, colors):
        times = results[name]['history']['epoch_time']
        ax5.plot(times, color=color, label=name, linewidth=2, alpha=0.8, marker='o')
    ax5.set_xlabel('Epoch', fontsize=12)
    ax5.set_ylabel('Time (seconds)', fontsize=12)
    ax5.set_title('Training Time per Epoch', fontsize=14, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)

    # 6. 最终性能对比（柱状图）
    ax6 = plt.subplot(2, 3, 6)
    final_accs = [results[name]['history']['test_acc'][-1] for name in optimizer_names]
    bars = ax6.bar(range(len(optimizer_names)), final_accs, color=colors, alpha=0.8)
    ax6.set_xticks(range(len(optimizer_names)))
    ax6.set_xticklabels(optimizer_names, rotation=15, ha='right')
    ax6.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax6.set_title('Final Test Accuracy', fontsize=14, fontweight='bold')
    ax6.set_ylim([95, 99])
    ax6.grid(True, alpha=0.3, axis='y')

    # 在柱状图上标注数值
    for bar, acc in zip(bars, final_accs):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{acc:.2f}%', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig('mnist_natural_gradient_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ 对比图表已保存: mnist_natural_gradient_comparison.png")
    plt.show()

    # ==================== 统计汇总 ====================

    print("\n" + "=" * 70)
    print("训练结果统计")
    print("=" * 70)

    print(f"\n{'优化器':<25} {'最终测试准确率':<15} {'最佳测试准确率':<15} {'平均epoch时间':<15}")
    print("-" * 70)

    for name in optimizer_names:
        hist = results[name]['history']
        final_acc = hist['test_acc'][-1]
        best_acc = max(hist['test_acc'])
        avg_time = np.mean(hist['epoch_time'])

        print(f"{name:<25} {final_acc:<15.2f}% {best_acc:<15.2f}% {avg_time:<15.2f}s")

    print("\n" + "=" * 70)
    print("收敛速度分析")
    print("=" * 70)

    print(f"\n{'优化器':<25} {'达到95%准确率':<20} {'达到97%准确率':<20}")
    print("-" * 65)

    for name in optimizer_names:
        accs = results[name]['history']['test_acc']

        epoch_95 = next((i + 1 for i, acc in enumerate(accs) if acc >= 95.0), None)
        epoch_95_str = f"{epoch_95}轮" if epoch_95 is not None else "未达到"

        epoch_97 = next((i + 1 for i, acc in enumerate(accs) if acc >= 97.0), None)
        epoch_97_str = f"{epoch_97}轮" if epoch_97 is not None else "未达到"

        print(f"{name:<25} {epoch_95_str:<20} {epoch_97_str:<20}")

    print("\n" + "=" * 70)
    print("💡 关键发现")
    print("=" * 70)
    print("1. Diagonal Natural Gradient使用Fisher信息矩阵的对角近似")
    print("2. 相比Adam，Natural Gradient有更好的理论基础（信息几何）")
    print("3. 计算开销：Diagonal NG ≈ Adam < KFAC << 完整Natural Gradient")
    print("4. 在MNIST这样的简单任务上，差异可能不明显")
    print("5. 在更复杂的任务（深度网络、RNN）上Natural Gradient优势更大")
    print("=" * 70)


if __name__ == '__main__':
    main()
