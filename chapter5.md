# 第 5 章 变分法与能量泛函：PDE 的另一种视角 — [chapter5.md](chapter5.md)

### 5.1 开篇段落：从优化到演化

在经典的物理学和几何学中，许多现象，从肥皂泡的形状到热力学系统的平衡，都可以用最小化某种“能量”或“作用量”来描述。在计算机视觉中，我们借用这一思想：将图像恢复、分割、去噪等任务，建模为寻找一个能使特定**能量泛函（Energy Functional）**最小化的函数（即恢复后的图像）。

本章将系统介绍**变分法（Calculus of Variations）**。我们将学习如何设计这些能量泛函，如何通过**欧拉–拉格朗日（Euler–Lagrange, E-L）方程**将泛函最小化问题转化为一个稳态的 PDE，以及如何通过**梯度流**将其转化为一个时间演化 PDE。这种视角为我们提供了比直接设计 PDE 更灵活、更具物理或几何意义的建模工具。

### 5.2 从优化问题到变分问题：能量泛函与泛函导数

#### 5.2.1 能量泛函的构成

一个能量泛函 $E[u]$ 通常定义在图像区域 $\Omega$ 上，形式上是一个积分：

$$
E[u] = \int_{\Omega} L(\mathbf{x}, u, \nabla u) \, d\mathbf{x}
$$

其中，**拉格朗日密度** $L$ 决定了模型的行为。在图像处理中，$E[u]$ 几乎总是包含两项核心部分：

1.  **数据拟合项（$E_D$）：** 惩罚重建图像 $u$ 与观测数据 $f$ 之间的差异。它确保解不会偏离观测值太远。
2.  **正则化项（$E_R$）：** 施加先验约束（如平滑性、稀疏性），惩罚不希望出现的特性（如高频噪声）。它保证解具有良好的数学性质（例如唯一性和稳定性）。

$$
E[u] = E_D[u] + \lambda E_R[u]
$$
其中 $\lambda > 0$ 是正则化强度参数，控制着平滑与数据拟合之间的权衡。

#### 5.2.2 泛函导数（变分）

在普通微积分中，我们通过计算梯度 $\nabla f$ 并将其置零来寻找函数的极值点。在变分法中，我们寻找函数空间中的“极”，这需要计算**泛函导数**（也称为 Gâteaux 导数或变分导数）。

我们考虑对目标函数 $u$ 施加一个微小的、任意的扰动 $\epsilon \eta(\mathbf{x})$，其中 $\eta(\mathbf{x})$ 是一个测试函数，且在边界上为零。泛函 $E[u]$ 的变分定义为：
$$
\delta E[u, \eta] = \lim_{\epsilon \to 0} \frac{E[u + \epsilon \eta] - E[u]}{\epsilon}
$$
如果 $u$ 是泛函的极值点，那么对于所有合法的扰动 $\eta$，变分 $\delta E[u, \eta]$ 必须为零。

### 5.3 欧拉–拉格朗日方程推导与直观理解

欧拉–拉格朗日方程是将 $\delta E[u, \eta] = 0$ 转化为一个局部 PDE 的核心工具。

#### 5.3.1 欧拉–拉格朗日方程的推导（纲要）

我们考虑寻找 $u$ 使 $E[u]$ 最小。通过对 $\epsilon$ 求导并利用微积分的基本定理，我们得到：
$$
\delta E[u, \eta] = \int_{\Omega} \left( \frac{\partial L}{\partial u} \eta + \frac{\partial L}{\partial (\nabla u)} \cdot \nabla \eta \right) \, d\mathbf{x} = 0
$$

为了将 $\nabla \eta$ 项转化为 $\eta$ 项，我们使用**分部积分公式**（在多维空间中即散度定理 $\nabla \cdot (\mathbf{A} \eta) = \eta \nabla \cdot \mathbf{A} + \mathbf{A} \cdot \nabla \eta$）：

$$
\int_{\Omega} \frac{\partial L}{\partial (\nabla u)} \cdot \nabla \eta \, d\mathbf{x} = - \int_{\Omega} \nabla \cdot \left( \frac{\partial L}{\partial (\nabla u)} \right) \eta \, d\mathbf{x} + \oint_{\partial \Omega} \eta \left( \frac{\partial L}{\partial (\nabla u)} \right) \cdot \mathbf{n} \, dS
$$

如果我们假设 $\eta$ 在边界 $\partial \Omega$ 上为零（对应 Dirichlet 边界条件），则边界积分消失。将结果代回 $\delta E[u, \eta] = 0$，并提取公共因子 $\eta$，根据变分法基本引理（如果 $\int f \eta \, dx = 0$ 对所有 $\eta$ 成立，则 $f=0$），我们得到：

**二维 E-L 方程（极值条件）：**
$$
\frac{\partial L}{\partial u} - \nabla \cdot \left( \frac{\partial L}{\partial (\nabla u)} \right) = 0
$$

#### 5.3.2 E-L 方程的物理意义

E-L 方程是描述泛函极值点的 PDE。它代表了一种**力学平衡**。在平衡点，作用在函数 $u$ 上的所有“力”（由 $L$ 的各个分量导出）必须相互抵消，使得系统的总能量变化为零。因此，E-L 方程是一个**稳态的（Steady-State）**或**静止的** PDE。

### 5.4 经典能量模型：Tikhonov 正则化与 TV 正则化

#### 5.4.1 Tikhonov 正则化（$L_2$ 梯度）

Tikhonov 模型，也称为 $L_2$ 平滑，是最早用于正则化的方法之一，它将图像去噪建模为：

$$
E_{Tikhonov}[u] = \frac{1}{2} \int (u - f)^2 \, dx + \frac{\lambda}{2} \int |\nabla u|^2 \, dx
$$

**E-L 方程推导：**
拉格朗日密度 $L = \frac{1}{2} (u-f)^2 + \frac{\lambda}{2} |\nabla u|^2$.
1.  $\frac{\partial L}{\partial u} = u - f$
2.  $\frac{\partial L}{\partial (\nabla u)} = \lambda \nabla u$

代入 E-L 方程得到：
$$
(u - f) - \nabla \cdot (\lambda \nabla u) = 0
$$
简化后得到：
$$
-\lambda \Delta u + u = f
$$
这是个**线性椭圆型 PDE**。由于 $\Delta u$ 是所有二阶导数的和，它会均匀地惩罚所有方向上的变化，导致图像在去噪的同时**边缘模糊**。

#### 5.4.2 全变差（Total Variation, TV）正则化

全变差正则化由 Rudin, Osher, Fatemi (ROF, 1992) 引入，解决了 Tikhonov 模型过度平滑边缘的问题。

$$
E_{TV}[u] = \frac{1}{2} \int (u - f)^2 \, dx + \lambda \int |\nabla u| \, dx
$$

TV 惩罚的是梯度的 $L_1$ 范数。由于 $L_1$ 范数倾向于产生**稀疏解**（即梯度场 $\nabla u$ 稀疏），这意味着大多数区域的梯度趋近于零（平坦），但允许在少数区域（边缘）出现大的、不连续的梯度。

**TV 的 E-L 次梯度条件：**
由于 $|\nabla u|$ 在 $\nabla u = 0$ 处不可微，我们使用次梯度理论，其 E-L 形式为：
$$
(u - f) - \lambda \nabla \cdot \left( \frac{\nabla u}{|\nabla u|} \right) = 0
$$
其中，$\nabla \cdot \left( \frac{\nabla u}{|\nabla u|} \right)$ 是**平均曲率（Mean Curvature）**的表达式。这个方程表明，解 $u$ 在图像平坦区域（低曲率）进行平滑，但在高曲率（边缘）区域停止平滑，从而保持边缘。

### 5.5 梯度流与 PDE：从能量下降到时间演化方程

设计一个能量泛函 $E[u]$ 之后，我们如何找到其最小值 $u^*$？

我们可以将 $u$ 视为随时间 $t$ 演化的函数 $u(x, t)$，让它沿着能量下降最快的方向移动，直到达到稳态。这个演化过程就是**梯度流（Gradient Flow）**。

#### 5.5.1 梯度流方程

函数的演化速度正比于泛函的负梯度：
$$
\frac{\partial u}{\partial t} = - \frac{\delta E}{\delta u}
$$
由于 $\frac{\delta E}{\delta u}$ 就是 E-L 方程的左边项，我们只需将 E-L 方程置零的条件转化为演化项：

**Tikhonov 模型的梯度流：**
$$
\frac{\partial u}{\partial t} = - \left( -\lambda \Delta u + u - f \right) = \lambda \Delta u - u + f
$$
这个方程是一个**非齐次热方程**。随着 $t \to \infty$，$\frac{\partial u}{\partial t} \to 0$，解收敛到稳态 E-L 解。

**TV 模型的梯度流（ROF去噪）：**
$$
\frac{\partial u}{\partial t} = - (u - f) + \lambda \nabla \cdot \left( \frac{\nabla u}{|\nabla u|} \right)
$$
这个非线性抛物型 PDE 是通过迭代方式求解 TV 去噪问题的基础。

#### Rule-of-Thumb (建模策略)

> **变分法建模 Rule-of-Thumb:**
> 1. **设计能量（先验）:** 确定你希望解 $u$ 具有的特性（平滑性、稀疏性、边缘保持）。将这些特性量化为正则项 $E_R$。
> 2. **设计数据项（观测）:** 确定观测过程（去噪、去模糊、插值）如何影响 $u$，将其量化为 $E_D$.
> 3. **选择求解路径:**
>    *   如果需要解析理解或快速收敛：求 E-L 方程（稳态 PDE）。
>    *   如果需要迭代算法或模拟物理过程：构建梯度流 PDE（时间演化）。

### 5.6 约束与多项式正则项：多通道 / 向量值图像

在处理多通道图像（如 RGB）或向量场（如光流 $u = (u_x, u_y)$）时，正则项的设计需要扩展到向量梯度。

对于一个向量值函数 $\mathbf{u} = (u_1, u_2, \ldots, u_n)$，其正则化项通常基于**梯度张量** $\nabla \mathbf{u}$。

#### 5.6.1 各向异性 (Anisotropic)

将正则化独立应用于每个通道，这是最简单的做法：
$$
E_{Anisotropic} (\mathbf{u}) = \sum_{i=1}^{n} \int_{\Omega} |\nabla u_i| \, dx
$$
在 TV 去噪中，各向异性 TV（A-TV）虽然更容易数值实现，但可能会在强边缘处产生颜色失真，因为它没有耦合不同通道之间的平滑性。

#### 5.6.2 各向同性 (Isotropic)

将正则化应用于梯度的 $L_2$ 范数，保持向量的整体结构：
$$
E_{Isotropic} (\mathbf{u}) = \int_{\Omega} ||\nabla \mathbf{u}|| \, dx = \int_{\Omega} \sqrt{\sum_{i=1}^n |\nabla u_i|^2} \, dx
$$
对于彩色图像，各向同性 TV（I-TV）确保了在边缘处所有通道同步平滑或停止平滑，从而更好地保持颜色一致性，但在数值上比 A-TV 更具挑战性。

### 5.7 数求解：梯度下降、共轭梯度与分裂方法简介

当 E-L 方程是非线性或非可微时（如 TV 模型），我们必须依赖高级的迭代优化方法。

#### 5.7.1 挑战：非光滑性

ROF 模型的难点在于 TV 正则项的非光滑性。传统的牛顿法或共轭梯度法（CG）要求目标函数可微，因此不能直接应用。直接使用梯度流的显式差分法（简单梯度下降）由于步长限制和非光滑性，收敛速度极慢且数值稳定性差。

#### 5.7.2 分裂方法（ADMM）

**交替方向乘子法（Alternating Direction Method of Multipliers, ADMM）**是一种解决具有可分离结构约束优化问题的强大方法，特别适用于 TV 模型。

**ADMM 的核心思想：**

1.  **变量分裂：** 将原问题 $\min_u E_D[u] + \lambda E_R[u]$ 转化为一个带约束的等价问题。
    例如，对于 TV 模型，引入辅助变量 $v$:
    $$
    \min_{u, v} \frac{1}{2} \|u-f\|^2 + \lambda \|v\|_1 \quad \text{subject to } v = \nabla u
    $$
    （注意：这里的范数 $\parallel \cdot \parallel$ 是离散 $L_2$ 范数，$\parallel \cdot \parallel_1$ 是离散 $L_1$ 范数。）

2.  **增广拉格朗日量：** 定义增广拉格朗日函数 $L_{\rho}(u, v, y)$，其中 $y$ 是拉格朗日乘子，$\rho$ 是惩罚参数。

3.  **交替最小化：** ADMM 迭代地最小化 $u$ 和 $v$，同时更新乘子 $y$：
    *   **$u$ 子问题（数据项优化）：** $\min_u L_{\rho}(u, v^k, y^k)$。这通常是一个二次凸优化问题，可以通过 FFT 加速求解，因为它通常对应一个稀疏线性系统。
    *   **$v$ 子问题（正则项优化）：** $\min_v L_{\rho}(u^{k+1}, v, y^k)$。由于正则项是 $L_1$ 范数，这个子问题的解是解析的，被称为**收缩算子（Shrinkage Operator）**或**软阈值算子（Soft Thresholding）**。
    *   **乘子更新：** $y^{k+1} = y^k + \rho (\nabla u^{k+1} - v^{k+1})$。

通过这种分裂，我们将一个难以直接求解的非光滑问题，拆分成了个易于解析或快速求解的凸子问题。

### 5.8 与图模型 / MRF / CRF 的联系

变分法是连续域的场模型，而马尔科夫随机场（MRF）和条件随机场（CRF）是离散域的概率图模型。它们在能量函数上具有深刻的对应关系。

当我们对连续能量泛函 $E[u]$ 进行离散化时，积分 $\int_{\Omega} (\cdot) \, dx$ 被转化为网格点上的求和 $\sum_{i} (\cdot)$.

| 连续变分模型 | 离散图模型 (MRF/CRF) |
| :--- | :--- |
| **函数 $u(\mathbf{x})$** | **节点变量 $u_i$** (像素值) |
| **数据拟合项 $E_D = \int (u-f)^2 dx$** | **一元势能 $E_{unary}(u_i)$** (惩罚 $u_i$ 偏离 $f_i$ 的程度) |
| **正则项 $E_R = \int |\nabla u|^p dx$** | **二元势能 $E_{pair}(u_i, u_j)$** (惩罚相邻像素 $u_i, u_j$ 之间的差异) |

例如，离散化后的 Tikhonov 泛函：
$$
E_{discrete}[u] \propto \sum_{i} (u_i - f_i)^2 + \lambda \sum_{i \sim j} (u_i - u_j)^2
$$
其中 $i \sim j$ 表示相邻像素。这完美对应于一具有二次势能的 MRF 模型。

### 5.9 本章小结

本章将计算机视觉问题转化为在函数空间中最小化能量泛函的变分问题。我们学习了如何通过 E-L 方程获得稳态解，以及如何通过梯度流获得迭代的演化 PDE。

| 概念 | 描述 | Tikhonov ($L_2$) | TV ($L_1$) |
| :--- | :--- | :--- | :--- |
| **正则项** | 施加先验平滑约束 | $\int |\nabla u|^2 dx$ | $\int |\nabla u| dx$ |
| **稳态 PDE (E-L)** | 平衡状态方程 | $-\lambda \Delta u + u = f$ (线性) | $-(u-f) + \lambda \nabla \cdot (\frac{\nabla u}{|\nabla u|}) = 0$ (非线性) |
| **核心特性** | 对边缘的处理 | 过度平滑，模糊边缘 | 边缘保持，去噪效果好 |
| **数值求解** | 常用方法 | 快速傅里叶变换，共轭梯度法 | ADMM, Primal-Dual 方法 (需处理非光滑性) |

---

### 5.10 习题与参考答案

#### 基础题

**练习 5.1 (E-L 方程的推导检验)**
给定泛函 $E[u] = \int_{\Omega} \left( \frac{1}{2} (u-f)^2 + \lambda u_x^2 \right) dx dy$. (其中 $u_x$ 是 $u$ 对 $x$ 的偏导数)。请推导其对应的欧拉–拉格朗日方程。

*   **Hint:** 拉格朗日密度 $L = \frac{1}{2} (u-f)^2 + \lambda u_x^2$. 注意 $L$ 仅依赖于 $u$ 和 $u_x$，不依赖于 $u_y$。

<details>
<summary>查看答案</summary>
<br>

拉格朗日密度 $L = \frac{1}{2} (u-f)^2 + \lambda u_x^2$. E-L 方程的一般形式是：
$$
\frac{\partial L}{\partial u} - \frac{\partial}{\partial x} \left( \frac{\partial L}{\partial u_x} \right) - \frac{\partial}{\partial y} \left( \frac{\partial L}{\partial u_y} \right) = 0
$$

1.  $\frac{\partial L}{\partial u} = u - f$
2.  $\frac{\partial L}{\partial u_x} = 2 \lambda u_x$
3.  $\frac{\partial L}{\partial u_y} = 0$

代入 E-L 方程：
$$
(u - f) - \frac{\partial}{\partial x} (2 \lambda u_x) - 0 = 0
$$
最终得到 PDE：
$$
u - f - 2 \lambda u_{xx} = 0
$$
这个模型只对 $x$ 方向进行平滑，是**各向异性** Tikhonov 正则化的一个简单示例。

</details>

**练习 5.2 (Tikhonov 模型的梯度流)**
写出 Tikhonov 模型的梯度流 PDE：
$$
E_{Tikhonov}[u] = \frac{1}{2} \int (u - f)^2 \, dx + \frac{\lambda}{2} \int |\nabla u|^2 \, dx
$$
并解释在没有数据项（即 $f=0$）时，该梯度流 PDE 对应哪个经典的物理过程？

*   **Hint:** 梯度流 $\frac{\partial u}{\partial t} = - \frac{\delta E}{\delta u}$。当 $f=0$ 时，只剩下正则化项的负梯度。

<details>
<summary>查看答案</summary>
<br>

Tikhonov 模型的 E-L 变分导数（即 $\frac{\delta E}{\delta u}$）为 $-( \lambda \Delta u - u + f)$.
因此，梯度流 PDE 为：
$$
\frac{\partial u}{\partial t} = - \frac{\delta E}{\delta u} = \lambda \Delta u - u + f
$$

当没有数据项（$f=0$）时，梯度流方程变为：
$$
\frac{\partial u}{\partial t} = \lambda \Delta u - u
$$
如果进一步忽略 $-u$ 项（假设能量为 $E[u] = \frac{\lambda}{2} \int |\nabla u|^2 dx$），我们得到 $\frac{\partial u}{\partial t} = \lambda \Delta u$。
这对应于经典的**线性热传导方程**（扩散方程）。在物理上，它描述了热量在介质中均匀耗散的过程，对应于图像中的全局高斯平滑。

</details>

**练习 5.3 (ADMM 的必要性)**
为什么说对于 TV 去噪模型（ROF 模型），相比于简单的梯度下降或求解 E-L 稳态 PDE，交替方向乘子法（ADMM）是更常用且更高效的数值方法？

*   **Hint:** 关注 TV 泛函的数学性质（非光滑性）和 ADMM 如何处理这种性质（分裂）。

<details>
<summary>查看答案</summary>
<br>

1.  **非光滑性挑战：** TV 泛函在 $\nabla u = 0$ 处不可微。这使得标准的 E-L 稳态 PDE 成为一个非光滑问题，传统的微分优化方法（如牛顿法、CG）无法直接应用，或者收敛速度极慢。
2.  **梯度流的局限性：** 虽然 TV 梯度流 PDE 可以迭代求解，但它是一个**强非线性抛物型方程**，需要非常小的显式时间步长 $\tau$ 才能保证数值稳定（CFL 条件），导致计算效率低下。
3.  **ADMM 的优：** ADMM 采用变量分裂策略，将非光滑的 $L_1$ 正则项分离出来。这使得 $u$ 子问题（二次光滑）和 $v$ 子问题（$L_1$ 范数）都可以快速、解析地求解（$v$ 子问题通过软阈值），从而极大地提高了收敛速度和数值稳定性。

</details>

#### 挑战题

**练习 5.4 (TV 模型的曲率解释)**
TV 模型的梯度流 PDE 中包含核心正则项 $\nabla \cdot \left( \frac{\nabla u}{|\nabla u|} \right)$。在几何学中，对于二维曲面 $z=u(x, y)$，这个表达式与平均曲率 $H$ 成正比。请解释，为什么将去噪过程驱动为“平均曲率流”可以实现边缘保持？

*   **Hint:** 想象图像是一个三维曲面。曲率在平坦区域（噪声）和尖锐边缘（图像特征）上的差异。

<details>
<summary>查看答案</summary>
<br>

1.  **曲率与曲面：** 将图像强度 $u(x, y)$ 视为一个曲面 $z = u(x, y)$。平均曲率 $H$ 描述了该曲面在某点处的“弯曲”程度。
2.  **噪声区：** 在图像的平坦区域，噪声导致曲面出现大量的微小、高频的波动。这些高频波动对应于**高曲率**。平均曲率流驱动曲面向零曲率方向发展，有效地“压平”这些高曲率的噪声尖峰。
3.  **边缘区域：** 尖锐的图像边缘对应于曲面上的陡峭斜坡，但在斜坡的内部（在边缘线上），曲面本身可能在切线方向上相对平坦（即曲率较低）。曲率流倾向于平滑所有高曲率区域，但在**边缘本身（即大梯度区域）**，由于曲率流的方向是垂直于等值线的，它不会过度平滑沿边缘方向的像素，从而实现边缘保持。

</details>

**练习 5.5 (泛函组合与 E-L 方程)**
假设我们要同时进行去噪和去模糊（Deconvolution）。我们使用以下能量泛函：
$$
E[u] = \frac{1}{2} \int (K * u - f)^2 \, dx + \lambda \int |\nabla u|^2 \, dx
$$
其中 $K$ 是模糊核，$K * u$ 表示卷积。请推导这个泛函的欧拉–拉格朗日方程。

*   **Hint:** 数据项 $L_D = \frac{1}{2} (K * u - f)^2$. 记住对 $u$ 的偏导 $\frac{\partial (K * u)}{\partial u}$ 是 $K$ 的伴随算子 $K^T$（在连续域是 $K$ 的反转并卷积）。

<details>
<summary>查看答案</summary>
<br>

拉格朗日密度 $L = L_D + L_R$, 其中 $L_R = \lambda |\nabla u|^2 / 2$.

1.  **正则项部分：** 与 Tikhonov 相同，导数为 $-\lambda \Delta u$.
2.  **数据项部分：**
    *   $\frac{\partial L_D}{\partial (\nabla u)}$ 仍然为零（因为 $L_D$ 不直接依赖于 $\nabla u$）。
    *   $\frac{\partial L_D}{\partial u} = (K * u - f) \cdot \frac{\partial (K * u)}{\partial u}$.
    在连续域中， $\frac{\partial (K * u)}{\partial u}$ 对应于与 $K$ 的转置（时间/空间反转）进行卷积，即 $K^T$.
    所以，数据项的变分导数为 $\frac{\delta E_D}{\delta u} = K^T * (K * u - f)$.

3.  **E-L 方程：** $\frac{\delta E}{\delta u} = 0$
    $$
    K^T * (K * u - f) - \lambda \Delta u = 0
    $$
    整理后得到一个线性 PDE：
    $$
    K^T * K * u - K^T * f - \lambda \Delta u = 0
    $$

</details>

**练习 5.6 (开放性思考：变分与深度学习的集成)**
请讨论一种使用变分能量泛函作为深度学习模型**损失函数**的设计思路。具体来说，如果使用一个 CNN $G(\cdot)$ 来预测去噪图像 $u = G(f)$，如何构建一个损失函数 $L_{Var}$ 来融合变分法和数据驱动学习？

*   **Hint:** 损失函数应是能量泛函 $E[u]$ 的离散形式。将 CNN 的输出 $u$ 代入 $E[u]$。

<details>
<summary>查看答案</summary>
<br>

我们可以将整个离散化的变分能量泛函 $E_{discrete}[u]$ 作为 CNN 的损失函数 $L_{Var}$，用于训练网络参数 $\theta$.

$$
L_{Var}(\theta) = E_{discrete}[G(f; \theta)] = \sum_{i} E_{D, i} + \lambda \sum_{i} E_{R, i}
$$

1.  **数据项损失：** $E_D$ 确保网络输出 $u$ 拟合观测 $f$ 或真实标签 $u_{true}$。
    *   如果是自监督去噪（无 $u_{true}$）：$E_{D} \propto \sum (G(f) - f)^2$.
    *   如果是监督学习：$E_{D} \propto \sum (G(f) - u_{true})^2$.
2.  **正则项损失：** $E_R$ 施加变分先验，引导 CNN 输出更符合物理或几何特性的结果。
    *   使用离散的 TV 范数作为正则项： $E_{R} = \sum_{i \sim j} |G(f)_i - G(f)_j|$.

最终损失函数可以表示为：
$$
L_{Var}(\theta) = \sum_{i} (G(f_i; \theta) - u_{true, i})^2 + \lambda \sum_{i} |\nabla G(f_i; \theta)|
$$
通过最小化这个损失，网络不仅学习了像素级的映射，还学习了如何满足全局的 TV 平滑约束，这是一种强大的**物理约束正则化**。

</details>

### 5.11 常见陷阱与错误 (Gotchas)

1.  **忽略边界条件对 E-L 方程的影响：** 标准的 E-L 方程 $\frac{\delta E}{\delta u} = 0$ 成立的前提是 Dirchlet 边界条件（函数值固定）。如果采用 Neumann 边界条件（法向梯度为零，即 $\frac{\partial u}{\partial \mathbf{n}}=0$），E-L 推导会要求**自然边界条件** $\frac{\partial L}{\partial (\nabla u)} \cdot \mathbf{n} = 0$ 必须得到满足。在数值实现中，错误处理边界条件会导致能量泄漏或人工边界伪影。

2.  **显式时间步进的稳定性问题：** 试图使用简单的显式有限差分方法来求解非线性梯度流 PDE（如 TV 模型或各向异性扩散）。这些 PDE 往往是“刚性的”（Stiff），意味着时间导数变化极快。
    **Rule-of-Thumb:** 绝大多数实用的非线性扩散和变分梯度流（尤其是涉及到二阶导数 $\Delta u$ 或曲率 $\nabla \cdot (\frac{\nabla u}{|\nabla u|})$ 的项）都需要使用**隐式**或**半隐式**的时间步进方案来保证数值稳定性，即使牺牲部分计算效率。

3.  **TV 模型中的阶梯效应（Staircasing Artifacts）：** 虽然 TV 正则化可以有效保持边缘，但它强烈倾向于生成**分段常数**的图像。在平滑梯度区域（如天空或阴影），TV 优化可能会将平滑的过渡区域分解成一系列不自然的常数值“台阶”。这是 $L_1$ 范数固有的陷。
    **解决方法：** 使用更复杂的正则化项，例如结合 $L_2$ 和 $L_1$ 的混合正则化，或使用高阶 TV（Second-order TV）。

4.  **ADMM 参数的敏感性：** 使用 ADMM 求解 TV 模型时，惩罚参数 $\rho$ 的选择至关重要。$\rho$ 控制着约束 $v=\nabla u$ 的执行力度。
    *   $\rho$ 过小：约束执行不力，解可能不收敛或收敛到次优解。
    *   $\rho$ 过大：收敛速度变慢，且迭代过程中 $u$ 和 $v$ 子问题可能出现数值问题。
    **Rule-of-Thumb:** 成功的 ADMM 实现通常需要一种自适应调整 $\rho$ 的策略，例如根据残差 $\parallel v - \nabla u \parallel$ 和对偶残差 $\parallel \nabla \cdot y \parallel$ 的大小来动态调整。
