# Taichi Camping Simulator

一个用 Python 和 Taichi 编写的交互式 3D 溪畔露营场景。吉姆尼停在树下，溪流绕过河石跌入浅潭。一片落叶可能停在随风起伏的天幕上，沿挡风玻璃滑下，也可能在水面激起涟漪，顺流漂走。

![实机画面：溪边的吉姆尼、天幕、帐篷和篝火](woodland_preview.png)

## 快速开始

项目已在 Linux、Python 3.8 和 Taichi 1.7.3 下验证。交互模式需要图形桌面。程序优先使用 CUDA，初始化失败时尝试 Vulkan。仓库包含两款车辆的运行时网格，首次运行时 Taichi 会编译计算内核。

```bash
git clone https://github.com/jasonleecode/taichi-camping-simulator.git
cd taichi-camping-simulator
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "taichi==1.7.3" numpy Pillow
python woodland.py
```

**快速看夜景**，从晚上 10 点开始，每 30 秒完成一次昼夜循环：

```bash
python woodland.py --vehicle suzuki_jimny --hour 22 --cycle 30
```

**保存一张营地照片**，在有可用计算后端的环境中可以离屏渲染：

```bash
python woodland.py --hour 17 --snapshot campsite.png
```

## 操作

| 输入 | 功能 |
| --- | --- |
| 按住鼠标右键拖动 | 水平环绕营地，垂直调整俯仰角 |
| 滚轮 | 拉近或拉远 |
| ↑ / ↓ | 加快或放慢昼夜交替。默认每轮 300 秒，最短 30 秒 |
| V | 在白色 Jimny Sierra 和绿色 Suzuki Jimny 之间切换 |
| Esc | 退出 |

窗口显示场景时间、循环时长、车型、FPS 和渲染后端。运行 `python woodland.py --help` 可查看启动选项。

## 场景里的模拟

- **风和布料**：同一随机风场驱动树枝、草叶、天幕、火焰和余烬。天幕通过固定挂点与拉伸、剪切、弯曲弹簧保持张力。阵风经过时，布面起伏，树影也跟着移动。
- **落叶和溪流**：落叶与车辆三角网格及变形的天幕做碰撞检测。叶片入水后沿受河石影响的流场漂浮，小瀑布下的飞溅由粒子表现。
- **昼夜光照**：太阳移动时树影随之转向。入夜后，篝火照亮岸边，流星飞过时地面会短暂变亮。
- **飞鸟**：燕子、乌鸦和鸥鸟偶尔掠过，群体大小和三维航线随机。转动视角可以继续追踪同一群鸟。

## 代码与资源

[woodland.py](woodland.py) 实现场景、物理更新和 Taichi 渲染内核。[woodland_birds.py](woodland_birds.py) 负责飞鸟几何、航线和振翅动画。[assets](assets/) 保存车辆源模型、贴图、转换脚本和运行时网格。早期的像素风树示例可单独用 `python pixel_tree.py` 运行。

绿色车型基于 inƨane 的 **SUZUKI JIMNY**，使用 CC BY 4.0 许可。本项目对其做了网格简化、颜色烘焙和尺寸适配。[原始模型](https://sketchfab.com/3d-models/suzuki-jimny-942987d14be64808ad8dce51ad527c7c) · [作者](https://sketchfab.com/NEYCER) · [许可](https://creativecommons.org/licenses/by/4.0/) · [随附署名](assets/suzuki_jimny/license.txt)

白色车型来自项目提供的 2023 Suzuki Jimny Sierra OBJ 资源包，包内未附许可声明。
