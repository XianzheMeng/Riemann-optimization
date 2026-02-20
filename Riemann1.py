import numpy as np
import matplotlib.pyplot as plt
import torch


# ==================== 定义测试函数 ====================
def rosenbrock(x):
    """Rosenbrock函数"""
    return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2


def rosenbrock_hessian(x):
    """计算Hessian矩阵（用于自然梯度）"""
    x1, x2 = x[0].item(), x[1].item()
    h11 = 2 - 400 * x2 + 1200 * x1 ** 2
    h12 = -400 * x1
    h22 = 200
    return torch.tensor([[h11, h12], [h12, h22]], dtype=x.dtype)


# ==================== 四个优化器 ====================

def optimize_sgd(x0, n_steps=2000):
    """普通SGD"""
    x = x0.clone().requires_grad_(True)
    trajectory = [x.detach().numpy().copy()]

    lr = 0.0008
    for _ in range(n_steps):
        loss = rosenbrock(x)
        loss.backward()

        with torch.no_grad():
            x -= lr * x.grad
        x.grad.zero_()
        trajectory.append(x.detach().numpy().copy())

    return np.array(trajectory)


def optimize_momentum(x0, n_steps=2000):
    """SGD + Momentum"""
    x = x0.clone().requires_grad_(True)
    trajectory = [x.detach().numpy().copy()]

    lr = 0.001
    momentum = 0.8
    velocity = torch.zeros_like(x)

    for _ in range(n_steps):
        loss = rosenbrock(x)
        loss.backward()

        with torch.no_grad():
            velocity = momentum * velocity - lr * x.grad
            x += velocity
        x.grad.zero_()
        trajectory.append(x.detach().numpy().copy())

    return np.array(trajectory)


def optimize_adam(x0, n_steps=2000):
    """Adam优化器"""
    x = x0.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([x], lr=0.05)
    trajectory = [x.detach().numpy().copy()]

    for _ in range(n_steps):
        optimizer.zero_grad()
        loss = rosenbrock(x)
        loss.backward()
        optimizer.step()
        trajectory.append(x.detach().numpy().copy())

    return np.array(trajectory)


def optimize_natural_gradient(x0, n_steps=2000):
    """
    自然梯度方法（真正的测地线优化）
    核心思想：在黎曼流形上找最短路径
    使用Hessian的逆作为度量矩阵
    """
    x = x0.clone().requires_grad_(True)
    trajectory = [x.detach().numpy().copy()]

    lr = 0.02
    damping = 0.1  # 阻尼项，防止Hessian奇异

    for _ in range(n_steps):
        loss = rosenbrock(x)
        loss.backward()

        with torch.no_grad():
            grad = x.grad.clone()

            # 计算Hessian（近似度量矩阵）
            H = rosenbrock_hessian(x)

            # 添加阻尼，确保正定
            H_damped = H + damping * torch.eye(2)

            # 自然梯度 = H^{-1} * grad
            # 这相当于在黎曼度量下的梯度
            try:
                natural_grad = torch.linalg.solve(H_damped, grad)
            except:
                natural_grad = grad  # 如果求解失败，退化为普通梯度

            # 更新
            x -= lr * natural_grad

        x.grad.zero_()
        trajectory.append(x.detach().numpy().copy())

    return np.array(trajectory)


# ==================== 运行优化 ====================

print("=" * 70)
print("优化实验：测试'高维空间更直路径'的想法")
print("起点: [-1.5, 2.5] → 最优点: [1.0, 1.0]")
print("=" * 70)

x0 = torch.tensor([-1.5, 2.5])

print("\n[1/4] 运行 SGD (欧氏空间梯度)...")
traj_sgd = optimize_sgd(x0)
loss_sgd_final = rosenbrock(torch.tensor(traj_sgd[-1])).item()
print(f"      终点: [{traj_sgd[-1, 0]:.4f}, {traj_sgd[-1, 1]:.4f}], 损失: {loss_sgd_final:.6f}")

print("[2/4] 运行 Momentum...")
traj_momentum = optimize_momentum(x0)
loss_mom_final = rosenbrock(torch.tensor(traj_momentum[-1])).item()
print(f"      终点: [{traj_momentum[-1, 0]:.4f}, {traj_momentum[-1, 1]:.4f}], 损失: {loss_mom_final:.6f}")

print("[3/4] 运行 Adam...")
traj_adam = optimize_adam(x0)
loss_adam_final = rosenbrock(torch.tensor(traj_adam[-1])).item()
print(f"      终点: [{traj_adam[-1, 0]:.4f}, {traj_adam[-1, 1]:.4f}], 损失: {loss_adam_final:.6f}")

print("[4/4] 运行 Natural Gradient (黎曼流形测地线)...")
traj_ng = optimize_natural_gradient(x0)
loss_ng_final = rosenbrock(torch.tensor(traj_ng[-1])).item()
print(f"      终点: [{traj_ng[-1, 0]:.4f}, {traj_ng[-1, 1]:.4f}], 损失: {loss_ng_final:.6f}")

# ==================== 可视化 ====================

fig = plt.figure(figsize=(18, 5))

# 子图1：等高线 + 路径
ax1 = plt.subplot(131)

xx = np.linspace(-2, 2, 300)
yy = np.linspace(-1, 3, 300)
X, Y = np.meshgrid(xx, yy)
Z = (1 - X) ** 2 + 100 * (Y - X ** 2) ** 2

levels = np.logspace(-1, 3.5, 30)
ax1.contour(X, Y, Z, levels=levels, cmap='gray', alpha=0.3, linewidths=0.5)

step_limit = 1000
ax1.plot(traj_sgd[:step_limit, 0], traj_sgd[:step_limit, 1], '-',
         color='#FF6B6B', label='SGD (Euclidean)', linewidth=2, alpha=0.7)
ax1.plot(traj_momentum[:step_limit, 0], traj_momentum[:step_limit, 1], '-',
         color='#4ECDC4', label='Momentum', linewidth=2, alpha=0.7)
ax1.plot(traj_adam[:step_limit, 0], traj_adam[:step_limit, 1], '-',
         color='#45B7D1', label='Adam', linewidth=2, alpha=0.7)
ax1.plot(traj_ng[:step_limit, 0], traj_ng[:step_limit, 1], '-',
         color='#FF1493', label='Natural Gradient (Geodesic)', linewidth=3, alpha=0.9)

ax1.plot(-1.5, 2.5, 'go', markersize=12, label='Start', zorder=10)
ax1.plot(1, 1, 'r*', markersize=20, label='Optimum', zorder=10)

ax1.set_xlabel('$x_1$', fontsize=13)
ax1.set_ylabel('$x_2$', fontsize=13)
ax1.set_title('Optimization Paths', fontsize=14, fontweight='bold')
ax1.legend(fontsize=9, loc='upper right')
ax1.grid(True, alpha=0.2)

# 子图2：损失曲线
ax2 = plt.subplot(132)


def compute_losses(traj):
    losses = []
    for point in traj:
        loss = rosenbrock(torch.tensor(point)).item()
        losses.append(loss)
    return np.array(losses)


loss_sgd = compute_losses(traj_sgd)
loss_momentum = compute_losses(traj_momentum)
loss_adam = compute_losses(traj_adam)
loss_ng = compute_losses(traj_ng)

ax2.plot(loss_sgd, color='#FF6B6B', label='SGD', linewidth=2, alpha=0.7)
ax2.plot(loss_momentum, color='#4ECDC4', label='Momentum', linewidth=2, alpha=0.7)
ax2.plot(loss_adam, color='#45B7D1', label='Adam', linewidth=2, alpha=0.7)
ax2.plot(loss_ng, color='#FF1493', label='Natural Gradient', linewidth=3, alpha=0.9)

ax2.set_xlabel('Iteration', fontsize=13)
ax2.set_ylabel('Loss', fontsize=13)
ax2.set_title('Loss Convergence', fontsize=14, fontweight='bold')
ax2.set_yscale('log')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3, which='both')
ax2.set_ylim([1e-6, 1e3])

# 子图3：曲率对比
ax3 = plt.subplot(133)


def compute_curvature(traj):
    curvatures = []
    for i in range(2, len(traj)):
        v1 = traj[i - 1] - traj[i - 2]
        v2 = traj[i] - traj[i - 1]
        acc = v2 - v1
        path_len = np.linalg.norm(v1) + np.linalg.norm(v2)
        if path_len > 1e-10:
            curv = np.linalg.norm(acc) / path_len
            curvatures.append(curv)
    return np.array(curvatures)


def smooth(data, window=30):
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window) / window, mode='valid')


curv_sgd = smooth(compute_curvature(traj_sgd))
curv_momentum = smooth(compute_curvature(traj_momentum))
curv_adam = smooth(compute_curvature(traj_adam))
curv_ng = smooth(compute_curvature(traj_ng))

ax3.plot(curv_sgd, color='#FF6B6B', label='SGD', linewidth=2, alpha=0.7)
ax3.plot(curv_momentum, color='#4ECDC4', label='Momentum', linewidth=2, alpha=0.7)
ax3.plot(curv_adam, color='#45B7D1', label='Adam', linewidth=2, alpha=0.7)
ax3.plot(curv_ng, color='#FF1493', label='Natural Gradient', linewidth=3, alpha=0.9)

ax3.set_xlabel('Iteration', fontsize=13)
ax3.set_ylabel('Path Curvature (Euclidean)', fontsize=13)
ax3.set_title('Path Curvature', fontsize=14, fontweight='bold')
ax3.set_yscale('log')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('result_natural_gradient.png', dpi=300, bbox_inches='tight')
print("\n✓ 图片已保存: result_natural_gradient.png")
plt.show()

# ==================== 详细统计 ====================

print("\n" + "=" * 70)
print("详细统计结果")
print("=" * 70)

trajectories = {
    'SGD': traj_sgd,
    'Momentum': traj_momentum,
    'Adam': traj_adam,
    'Natural Gradient': traj_ng
}

for name, traj in trajectories.items():
    final_point = traj[-1]
    final_loss = rosenbrock(torch.tensor(final_point)).item()
    path_length = np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1))
    curv = compute_curvature(traj)
    avg_curv = np.mean(curv) if len(curv) > 0 else 0

    losses = compute_losses(traj)
    converged_step = np.where(losses < 0.01)[0]
    converged_step = converged_step[0] if len(converged_step) > 0 else len(traj)

    print(f"\n{name}:")
    print(f"  最终位置:   [{final_point[0]:.4f}, {final_point[1]:.4f}]")
    print(f"  最终损失:   {final_loss:.6f}")
    print(f"  收敛步数:   {converged_step} (loss < 0.01)")
    print(f"  路径长度:   {path_length:.3f}")
    print(f"  平均曲率:   {avg_curv:.6f}")

print("\n" + "=" * 70)
print("💡 关键洞察")
print("=" * 70)
print("Natural Gradient使用Hessian^{-1}作为度量矩阵")
print("这相当于在黎曼流形上找测地线（最短路径）")
print("虽然在欧氏空间看起来可能弯曲，但在黎曼度量下是'直'的！")
print("=" * 70)
