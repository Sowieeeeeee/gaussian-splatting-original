# 3D Gaussian Splatting 架构说明

## 项目不使用传统神经网络

这是一个常见的误解，需要澄清：**3D Gaussian Splatting 不是一个神经网络模型**。

### 核心区别

| 特性 | 传统 NeRF/神经网络 | 3D Gaussian Splatting |
|------|-----------------|---------------------|
| 场景表示 | 隐式 MLP 函数 | 显式 3D 高斯点集合 |
| 参数 | 网络权重 (MLP) | 点的几何和颜色参数 |
| 优化方式 | 反向传播训练网络 | 梯度下降优化参数 |
| 推理 | 网络 forward pass | 光栅化/可见性计算 |
| 训练速度 | 较慢 (小时) | 很快 (分钟) |
| 渲染速度 | 较慢 (秒/帧) | 很快 (毫秒/帧) |

### 实现细节

#### 1. 主要参数（非网络）
项目的核心是 `GaussianModel` 类，它存储的是**显式参数张量**，而非网络层：

```python
# scene/gaussian_model.py
class GaussianModel:
    def __init__(self, ...):
        # 这些都是可优化的张量，不是网络层
        self._xyz = nn.Parameter(...)            # 位置
        self._features_dc = nn.Parameter(...)    # 颜色系数 (DC)
        self._features_rest = nn.Parameter(...)  # 颜色系数 (残差)
        self._scaling = nn.Parameter(...)        # 缩放
        self._rotation = nn.Parameter(...)       # 旋转
        self._opacity = nn.Parameter(...)        # 不透明度
        self._exposure = nn.Parameter(...)       # 曝光补偿
```

这些是**全局优化参数**，不是网络权重。

#### 2. 优化过程
```python
# train.py
# 直接对参数求梯度，没有网络推理
loss.backward()           # 计算梯度
optimizer.step()          # 更新参数
densify_and_prune(...)    # 增删点
```

#### 3. 渲染过程
```python
# gaussian_renderer/__init__.py
def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color, ...):
    # 调用 GaussianRasterizer（CUDA 光栅化器），不是网络推理
    rendered_image, radii, depth = rasterizer(
        means3D,      # 点位置
        means2D,      # 投影位置
        opacity,      # 透明度
        scales,       # 缩放
        rotations,    # 旋转
        colors,       # 颜色（SH 系数转换）
        ...
    )
```

**这是硬件加速的几何光栅化，不是神经网络推理。**

### PyTorch 的使用

项目使用 PyTorch，但仅为了：
1. **张量计算**：高效的 GPU 矩阵运算
2. **自动求导**：计算梯度
3. **优化器**：Adam 等梯度优化算法

而**不是**用来：
- 定义和训练神经网络层
- 运行网络 forward/backward pass
- 使用卷积、池化、激活函数等网络操作

### LPIPS 模块（唯一的网络）

项目中唯一的"真正"神经网络是 `lpipsPyTorch/`，用于**评估**（不是训练）：

```python
# metrics.py - 仅用于评价指标
lpipss.append(lpips(renders[idx], gts[idx], net_type='vgg'))
```

这是预训练的 VGG 特征提取器，用来计算感知损失指标 (Learned Perceptual Image Patch Similarity)。
**它不参与模型训练，只用于性能评估。**

### 为什么不是神经网络方法

1. **没有 forward 函数**
   - 没有 `nn.Module.forward()` 定义
   - 只有显式的几何光栅化

2. **参数不是网络权重**
   - 每个参数对应一个物理属性（位置、方向、颜色）
   - 而不是黑盒网络权重

3. **训练不是反向传播**
   - 直接对参数求梯度
   - 而不是通过网络堆栈反向传播

4. **推理不需要网络**
   - 给定参数和相机，直接光栅化
   - 不需要网络计算任何中间值

### 关键优势

因为不是神经网络，所以：
- ✅ **训练快速**：直接参数优化，无网络训练开销
- ✅ **可解释**：每个参数代表真实的几何属性
- ✅ **内存高效**：参数量只取决于点数，不是网络大小
- ✅ **实时渲染**：光栅化可完全 GPU 加速，毫秒级
- ✅ **易于修改**：可以灵活修改点的参数（剪枝、量化等）

### 总结

**3D Gaussian Splatting = 显式高斯点 + 物理光栅化 + 参数优化**

而不是

**NeRF/Neural Volume = 隐式网络 + 体积渲染 + 网络训练**

这就是为什么它既快又高质量——它避免了神经网络的计算开销，同时保留了基于学习的优化。

---

**参考文献**
- 原论文：[3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
- 代码结构：
  - `scene/gaussian_model.py`：参数存储和管理
  - `gaussian_renderer/__init__.py`：光栅化管道
  - `train.py`：优化循环
