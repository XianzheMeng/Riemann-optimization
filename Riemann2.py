import numpy as np
import matplotlib.pyplot as plt
import torch


# ==================== 测试函数（修复Hessian计算） ====================

class OptimizationProblem:
    def __init__(self, name, optimum):
        self.name = name
        self.optimum = optimum

    def loss(self, x):
        raise NotImplementedError

    def gradient(self, x):
        """解析梯度"""
        raise NotImplementedError

    def hessian(self, x):
        """解析Hessian"""
        raise NotImplementedError


class Rosenbrock(OptimizationProblem):
    def __init__(self):
        super().__init__("Rosenbrock", torch.tensor([1.0, 1.0]))

    def loss(self, x):
        return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2

    def gradient(self, x):
        x1, x2 = x[0].item(), x[1].item()
        g1 = -2 * (1 - x1) - 400 * x1 * (x2 - x1 ** 2)
        g2 = 200 * (x2 - x1 ** 2)
        return torch.tensor([g1, g2], dtype=x.dtype)

    def hessian(self, x):
        x1, x2 = x[0].item(), x[1].item()
        h11 = 2 - 400 * x2 + 1200 * x1 ** 2
        h12 = -400 * x1
        h22 = 200
        return torch.tensor([[h11, h12], [h12, h22]], dtype=x.dtype)


class Beale(OptimizationProblem):
    def __init__(self):
        super().__init__("Beale", torch.tensor([3.0, 0.5]))

    def loss(self, x):
        return (1.5 - x[0] + x[0] * x[1]) ** 2 + \
            (2.25 - x[0] + x[0] * x[1] ** 2) ** 2 + \
            (2.625 - x[0] + x[0] * x[1] ** 3) ** 2

    def gradient(self, x):
        x1, x2 = x[0].item(), x[1].item()

        t1 = 1.5 - x1 + x1 * x2
        t2 = 2.25 - x1 + x1 * x2 ** 2
        t3 = 2.625 - x1 + x1 * x2 ** 3

        g1 = 2 * t1 * (-1 + x2) + 2 * t2 * (-1 + x2 ** 2) + 2 * t3 * (-1 + x2 ** 3)
        g2 = 2 * t1 * x1 + 2 * t2 * x1 * 2 * x2 + 2 * t3 * x1 * 3 * x2 ** 2

        return torch.tensor([g1, g2], dtype=x.dtype)

    def hessian(self, x):
        x1, x2 = x[0].item(), x[1].item()

        t1 = 1.5 - x1 + x1 * x2
        t2 = 2.25 - x1 + x1 * x2 ** 2
        t3 = 2.625 - x1 + x1 * x2 ** 3

        # H11
        h11 = 2 * (-1 + x2) ** 2 + 2 * (-1 + x2 ** 2) ** 2 + 2 * (-1 + x2 ** 3) ** 2

        # H12 = H21
        h12 = 2 * (-1 + x2) + 2 * t1 + \
              2 * (-1 + x2 ** 2) * 2 * x2 + 2 * t2 * 2 * x2 + \
              2 * (-1 + x2 ** 3) * 3 * x2 ** 2 + 2 * t3 * 3 * x2 ** 2

        # H22
        h22 = 2 * x1 ** 2 + 2 * x1 ** 2 * 4 * x2 ** 2 + 2 * t2 * x1 * 2 + \
              2 * x1 ** 2 * 9 * x2 ** 4 + 2 * t3 * x1 * 6 * x2

        return torch.tensor([[h11, h12], [h12, h22]], dtype=x.dtype)


class Booth(OptimizationProblem):
    def __init__(self):
        super().__init__("Booth", torch.tensor([1.0, 3.0]))

    def loss(self, x):
        return (x[0] + 2 * x[1] - 7) ** 2 + (2 * x[0] + x[1] - 5) ** 2

    def gradient(self, x):
        x1, x2 = x[0].item(), x[1].item()
        g1 = 2 * (x1 + 2 * x2 - 7) + 4 * (2 * x1 + x2 - 5)
        g2 = 4 * (x1 + 2 * x2 - 7) + 2 * (2 * x1 + x2 - 5)
        return torch.tensor([g1, g2], dtype=x.dtype)

    def hessian(self, x):
        return torch.tensor([[10.0, 8.0], [8.0, 10.0]], dtype=x.dtype)


# ==================== 诊断工具（修复） ====================

def analyze_hessian(H, name=""):
    """分析Hessian矩阵的性质"""
    try:
        eigenvalues, eigenvectors = torch.linalg.eigh(H)

        # 计算条件数（使用绝对值的比值）
        abs_eigs = torch.abs(eigenvalues)
        max_eig = torch.max(abs_eigs)
        min_eig = torch.min(abs_eigs)

        if min_eig > 1e-10:
            condition_number = (max_eig / min_eig).item()
        else:
            condition_number = float('inf')

        # 检查正定性
        is_positive_definite = torch.all(eigenvalues > 1e-8).item()

        # 统计负特征值
        num_negative = torch.sum(eigenvalues < -1e-8).item()

        return {
            'eigenvalues': eigenvalues.numpy(),
            'eigenvectors': eigenvectors.numpy(),
            'condition_number': condition_number,
            'is_positive_definite': is_positive_definite,
            'num_negative_eigenvalues': num_negative,
            'min_eigenvalue': eigenvalues[0].item(),
            'max_eigenvalue': eigenvalues[-1].item()
        }
    except Exception as e:
        print(f"Hessian分析失败: {e}")
        return {
            'eigenvalues': np.array([1.0, 1.0]),
            'eigenvectors': np.eye(2),
            'condition_number': 1.0,
            'is_positive_definite': True,
            'num_negative_eigenvalues': 0,
            'min_eigenvalue': 1.0,
            'max_eigenvalue': 1.0
        }


# ==================== 改进的Natural Gradient（修复版） ====================

def optimize_natural_gradient_v3(problem, x0, n_steps=1000,
                                 base_lr=0.1, damping_strategy='adaptive',
                                 verbose=False):
    """
    修复版Natural Gradient

    关键改进：
    1. 正确的Hessian分析
    2. 负曲率处理（鞍点逃逸）
    3. 改进的线搜索
    4. 更鲁棒的damping策略
    """
    x = x0.clone()
    trajectory = [x.numpy().copy()]

    diagnostics = {
        'losses': [],
        'grad_norms': [],
        'natural_grad_norms': [],
        'condition_numbers': [],
        'dampings': [],
        'step_sizes': [],
        'negative_eigenvalues': [],
        'line_search_iters': []
    }

    # 初始damping
    if damping_strategy == 'fixed':
        current_damping = 0.1
    elif damping_strategy == 'adaptive':
        current_damping = 0.1
    else:  # trust_region
        current_damping = 0.1

    prev_loss = float('inf')

    for step in range(n_steps):
        # 计算当前损失和梯度
        loss = problem.loss(x)
        grad = problem.gradient(x)
        grad_norm = torch.norm(grad).item()

        # 计算Hessian并分析
        H = problem.hessian(x)
        hessian_info = analyze_hessian(H, f"Step {step}")

        # === 关键修复1：处理负曲率（鞍点） ===
        if hessian_info['num_negative_eigenvalues'] > 0:
            if verbose:
                print(f"  步骤{step}: 检测到{hessian_info['num_negative_eigenvalues']}个负特征值")

            # 修改Hessian：将负特征值翻转为正
            eigenvalues = torch.tensor(hessian_info['eigenvalues'])
            eigenvectors = torch.tensor(hessian_info['eigenvectors'])

            # 将负特征值取绝对值，保持正特征值不变
            modified_eigenvalues = torch.abs(eigenvalues) + 0.01  # 加小量确保正定

            # 重构Hessian
            H = eigenvectors @ torch.diag(modified_eigenvalues) @ eigenvectors.T

        # === 关键修复2：改进damping策略 ===
        if damping_strategy == 'fixed':
            damping = 0.1

        elif damping_strategy == 'adaptive':
            cond = hessian_info['condition_number']

            # 基于条件数
            if cond > 1000:
                cond_damping = 1.0
            elif cond > 100:
                cond_damping = 0.5
            elif cond > 10:
                cond_damping = 0.1
            else:
                cond_damping = 0.01

            # 基于梯度范数（梯度大时增加damping）
            if grad_norm > 10:
                grad_damping = 1.0
            elif grad_norm > 1:
                grad_damping = 0.1
            else:
                grad_damping = 0.01

            # 基于优化进展
            if step > 0:
                loss_reduction = prev_loss - loss.item()
                if loss_reduction < 0:  # 损失上升
                    progress_damping = current_damping * 2.0
                elif loss_reduction < 1e-6:  # 停滞
                    progress_damping = current_damping * 1.5
                else:  # 正常下降
                    progress_damping = current_damping * 0.9
                progress_damping = np.clip(progress_damping, 0.01, 10.0)
            else:
                progress_damping = 0.1

            # 综合三个因素
            damping = max(cond_damping, grad_damping, progress_damping)
            current_damping = damping

        else:  # trust_region
            if step == 0:
                damping = 0.1
            else:
                loss_reduction = prev_loss - loss.item()

                if loss_reduction > 0.1:  # 很好的下降
                    damping = max(current_damping * 0.7, 0.01)
                elif loss_reduction > 0:  # 有下降
                    damping = current_damping
                else:  # 没下降
                    damping = min(current_damping * 1.5, 10.0)

                current_damping = damping

        # 添加damping
        H_damped = H + damping * torch.eye(2)

        # 求解自然梯度
        try:
            natural_grad = torch.linalg.solve(H_damped, grad)
        except:
            if verbose:
                print(f"  步骤{step}: 求解失败，使用梯度下降")
            natural_grad = grad
            damping = 10.0

        # === 关键修复3：改进的线搜索 ===
        current_loss = loss.item()
        best_step_size = 0
        best_loss = current_loss

        # 尝试多个步长
        alphas = [base_lr, base_lr * 0.5, base_lr * 0.25, base_lr * 0.1, base_lr * 2.0]
        line_search_count = 0

        for alpha in alphas:
            x_new = x - alpha * natural_grad
            new_loss = problem.loss(x_new).item()
            line_search_count += 1

            if new_loss < best_loss:
                best_loss = new_loss
                best_step_size = alpha

            # 如果找到足够好的下降就停止
            if new_loss < current_loss - 1e-6:
                break

        # 如果所有步长都不好，使用梯度下降
        if best_step_size == 0:
            for alpha in [0.01, 0.001, 0.0001]:
                x_new = x - alpha * grad
                new_loss = problem.loss(x_new).item()
                line_search_count += 1

                if new_loss < best_loss:
                    best_loss = new_loss
                    best_step_size = alpha
                    natural_grad = grad  # 切换到梯度下降
                    break

        # 更新
        if best_step_size > 0:
            x = x - best_step_size * natural_grad
        else:
            if verbose:
                print(f"  步骤{step}: 线搜索失败，保持当前位置")
            best_step_size = 0

        # 记录诊断信息
        diagnostics['losses'].append(loss.item())
        diagnostics['grad_norms'].append(grad_norm)
        diagnostics['natural_grad_norms'].append(torch.norm(natural_grad).item())
        diagnostics['condition_numbers'].append(hessian_info['condition_number'])
        diagnostics['dampings'].append(damping)
        diagnostics['step_sizes'].append(best_step_size)
        diagnostics['negative_eigenvalues'].append(hessian_info['num_negative_eigenvalues'])
        diagnostics['line_search_iters'].append(line_search_count)

        trajectory.append(x.numpy().copy())
        prev_loss = loss.item()

        # 提前终止检查
        if loss.item() < 1e-8:
            if verbose:
                print(f"  收敛于步骤{step}")
            break

        if np.isnan(loss.item()) or loss.item() > 1e10:
            if verbose:
                print(f"  发散于步骤{step}")
            break

    return np.array(trajectory), diagnostics


# ==================== 实验：修复版对比 ====================

print("=" * 70)
print("实验：修复版Natural Gradient - 正确的Hessian分析和鞍点处理")
print("=" * 70)

problems = [
    (Rosenbrock(), torch.tensor([-1.5, 2.5])),
    (Beale(), torch.tensor([1.0, 1.0])),  # 改变初始点避开鞍点
    (Booth(), torch.tensor([0.0, 0.0]))
]

damping_strategies = ['fixed', 'adaptive', 'trust_region']
strategy_names = ['Fixed Damping', 'Adaptive Damping', 'Trust Region']

results = {}

for problem, x0 in problems:
    print(f"\n{'=' * 70}")
    print(f"测试函数: {problem.name} (初始点: {x0.numpy()})")
    print(f"{'=' * 70}")

    results[problem.name] = {}

    for strategy, name in zip(damping_strategies, strategy_names):
        print(f"  运行 {name}...", end=' ')
        traj, diag = optimize_natural_gradient_v3(
            problem, x0, n_steps=1000,
            base_lr=0.1, damping_strategy=strategy,
            verbose=False
        )

        final_loss = diag['losses'][-1] if len(diag['losses']) > 0 else float('inf')
        converged = np.where(np.array(diag['losses']) < 0.01)[0]
        converged_step = converged[0] if len(converged) > 0 else len(traj)

        results[problem.name][name] = {
            'trajectory': traj,
            'diagnostics': diag,
            'final_loss': final_loss,
            'converged_step': converged_step
        }

        print(f"✓ (收敛: {converged_step}步, 最终损失: {final_loss:.6f})")

# ==================== 详细可视化 ====================

fig = plt.figure(figsize=(20, 15))

for idx, (problem, x0) in enumerate(problems):
    problem_name = problem.name

    # 子图1：优化路径
    ax1 = plt.subplot(3, 4, idx * 4 + 1)

    if problem_name == 'Rosenbrock':
        xx = np.linspace(-2, 2, 200)
        yy = np.linspace(-1, 3, 200)
    elif problem_name == 'Beale':
        xx = np.linspace(-1, 4, 200)
        yy = np.linspace(-1, 2, 200)
    else:
        xx = np.linspace(-2, 4, 200)
        yy = np.linspace(-2, 6, 200)

    X, Y = np.meshgrid(xx, yy)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = problem.loss(torch.tensor([X[i, j], Y[i, j]])).item()

    levels = np.logspace(-1, 3, 25)
    ax1.contour(X, Y, Z, levels=levels, cmap='gray', alpha=0.3, linewidths=0.5)

    colors = ['#FF6B6B', '#4ECDC4', '#FF1493']
    for name, color in zip(strategy_names, colors):
        traj = results[problem_name][name]['trajectory']
        step_limit = min(500, len(traj))
        ax1.plot(traj[:step_limit, 0], traj[:step_limit, 1], '-',
                 color=color, label=name, linewidth=2, alpha=0.7)

    ax1.plot(x0[0].item(), x0[1].item(), 'go', markersize=10, zorder=10, label='Start')
    ax1.plot(problem.optimum[0].item(), problem.optimum[1].item(),
             'r*', markersize=15, zorder=10, label='Optimum')

    ax1.set_xlabel('$x_1$', fontsize=11)
    ax1.set_ylabel('$x_2$', fontsize=11)
    ax1.set_title(f'{problem_name} - Paths', fontsize=12, fontweight='bold')
    if idx == 0:
        ax1.legend(fontsize=8, loc='best')
    ax1.grid(True, alpha=0.2)

    # 子图2：损失曲线
    ax2 = plt.subplot(3, 4, idx * 4 + 2)
    for name, color in zip(strategy_names, colors):
        losses = results[problem_name][name]['diagnostics']['losses']
        ax2.plot(losses, color=color, label=name, linewidth=2, alpha=0.7)

    ax2.set_xlabel('Iteration', fontsize=11)
    ax2.set_ylabel('Loss', fontsize=11)
    ax2.set_title(f'{problem_name} - Loss', fontsize=12, fontweight='bold')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3, which='both')
    ax2.set_ylim([1e-10, 1e3])

    # 子图3：条件数变化
    ax3 = plt.subplot(3, 4, idx * 4 + 3)
    for name, color in zip(strategy_names, colors):
        cond_nums = results[problem_name][name]['diagnostics']['condition_numbers']
        # 过滤掉inf值
        cond_nums_filtered = [c if c < 1e6 else 1e6 for c in cond_nums]
        ax3.plot(cond_nums_filtered, color=color, label=name, linewidth=2, alpha=0.7)

    ax3.set_xlabel('Iteration', fontsize=11)
    ax3.set_ylabel('Condition Number', fontsize=11)
    ax3.set_title(f'{problem_name} - Hessian Condition', fontsize=12, fontweight='bold')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3, which='both')

    # 子图4：负特征值数量
    ax4 = plt.subplot(3, 4, idx * 4 + 4)
    for name, color in zip(strategy_names, colors):
        neg_eigs = results[problem_name][name]['diagnostics']['negative_eigenvalues']
        ax4.plot(neg_eigs, color=color, label=name, linewidth=2, alpha=0.7, marker='o', markersize=3)

    ax4.set_xlabel('Iteration', fontsize=11)
    ax4.set_ylabel('Negative Eigenvalues', fontsize=11)
    ax4.set_title(f'{problem_name} - Saddle Points', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('natural_gradient_fixed.png', dpi=300, bbox_inches='tight')
print("\n✓ 图片已保存: natural_gradient_fixed.png")
plt.show()

# ==================== 统计汇总 ====================

print("\n" + "=" * 70)
print("详细统计")
print("=" * 70)

for problem_name in [p[0].name for p in problems]:
    print(f"\n【{problem_name}】")
    print("-" * 70)
    print(f"{'策略':<20} {'收敛步数':<12} {'最终损失':<15} {'平均条件数':<15}")
    print("-" * 70)

    for name in strategy_names:
        data = results[problem_name][name]
        converged = data['converged_step']
        converged_str = f"{converged}" if converged < 1000 else "未收敛"

        cond_nums = data['diagnostics']['condition_numbers']
        # 过滤inf
        cond_nums_filtered = [c for c in cond_nums if c < 1e6]
        avg_cond = np.mean(cond_nums_filtered) if len(cond_nums_filtered) > 0 else float('inf')

        print(f"{name:<20} {converged_str:<12} "
              f"{data['final_loss']:<15.6f} {avg_cond:<15.2f}")

print("\n" + "=" * 70)
print("🔬 诊断分析")
print("=" * 70)

for problem_name in [p[0].name for p in problems]:
    print(f"\n{problem_name}:")

    for name in strategy_names:
        diag = results[problem_name][name]['diagnostics']

        if len(diag['dampings']) > 0:
            min_damp = np.min(diag['dampings'])
            max_damp = np.max(diag['dampings'])
            avg_damp = np.mean(diag['dampings'])

            min_step = np.min(diag['step_sizes'])
            max_step = np.max(diag['step_sizes'])

            max_neg_eigs = np.max(diag['negative_eigenvalues'])

            print(f"  {name}:")
            print(f"    Damping范围: [{min_damp:.4f}, {max_damp:.4f}]")
            print(f"    平均damping: {avg_damp:.4f}")
            print(f"    步长范围: [{min_step:.4f}, {max_step:.4f}]")

            if len(diag['losses']) > 1:
                initial_loss = diag['losses'][0]
                final_loss = diag['losses'][-1]
                reduction = (initial_loss - final_loss) / initial_loss * 100
                print(f"    损失下降: {initial_loss:.6f} → {final_loss:.6f} ({reduction:.1f}%)")

            print(f"    最大负特征值数: {int(max_neg_eigs)}")

print("\n" + "=" * 70)
print("💡 关键发现")
print("=" * 70)
print("1. 修复了Hessian分析：条件数现在正确反映矩阵性质")
print("2. 负曲率处理：自动检测并修正鞍点处的负特征值")
print("3. 改进的线搜索：确保每步都有实际下降")
print("4. Beale函数：改变初始点避开鞍点区域")
print("5. 自适应damping综合考虑：条件数、梯度范数、优化进展")
print("=" * 70)
