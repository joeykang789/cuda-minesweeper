# 扫雷 AI - CUDA GPU 版本

这是一个使用 CUDA 加速的扫雷 AI 实现，与 Python CPU 版本共享相同的 Philox RNG 和 AI 逻辑。

## 项目结构

```
cuda-minesweeper-git/
├── include/           # CUDA 头文件
│   ├── minesweeper_game.h   # 核心游戏逻辑和 AI
│   ├── minesweeper_types.h  # 类型定义
│   └── philox_rng.h         # Philox RNG CUDA 实现
├── src/               # CUDA 源文件
│   └── minesweeper_kernel.cu # Kernel 函数
├── philox_python.py   # Python Philox RNG (用于验证)
├── philox_saolei.py   # Python 扫雷环境 (用于验证)
├── run_cuda_experiments.py  # CUDA 实验脚本
├── build.bat          # Windows 构建脚本
├── Makefile           # Linux/macOS 构建文件
└── minesweeper.def    # DLL 导出定义
```

## 构建

### Windows

```batch
build.bat
```

需要安装 Visual Studio 2022 和 NVIDIA CUDA Toolkit。

### Linux/macOS

```bash
make
```

## 使用方法

```python
from run_cuda_experiments import GPUMemoryPool, run_super_merged_all

configs = [{
    "rows": 8, "cols": 8, "total_cells": 64,
    "mines": 10, "density": 10/64, "ar": 1.0,
    "trials": 1000
}]

pool = GPUMemoryPool(1024, 256)
results = run_super_merged_all(configs, base_seed=2026, pool=pool)
print(f"胜率: {results[0]['won']/results[0]['trials']:.1%}")
pool.free()
```

## AI 算法

1. **Philox RNG**: 计数器-based PRNG，与 Python 版本完全兼容
2. **迭代推理**: `infer_all_sh_iterative` 函数实现约束传播
3. **概率估计**: 当推理无法继续时，计算每个候选格子的地雷概率

## 与 CPU 版本的关系

此版本与 [saolei-cpu](https://github.com/yourusername/saolei-cpu) 共享相同的 RNG 和 AI 逻辑，确保结果一致性。

## 性能

- 16x16 中级 (40 地雷): ~2000 游戏/秒 (RTX 3080)
- 支持批量并行模拟数万局游戏
