# YOLO-MFG

主配置为 [yolo11-MFG.yaml](cfg/models/addv11/yolo11-MFG.yaml)。使用本项目的 `ultralytics` 包时，`YOLO("yolo11n-MFG.yaml")` 会加载该配置并选择 n 尺度。可将 `n` 换成 `s`、`m`、`l` 或 `x`。

| 论文名称 | 旧类名 | 主配置层号 | 对应结构 |
| --- | --- | --- | --- |
| [MGSA](nn/newadd/MGSA.py) | MBFD | 2、4、6、8 | 局部卷积、中程注意力和阶段相关的全局分支，拼接后进行通道重排和加权 |
| [FPD](nn/newadd/FPD.py) | FID 的三分支改版 | 17、20 | 融合抗混叠池化、多尺度深度卷积与 ECA、SPD-Conv 三路特征 |
| [GEA](nn/newadd/GEA.py) | DCAM | 23、24、25 | 在 P3、P4、P5 上将 Q/K/V 注意力与重参数化卷积分支相加，乘可学习门控后加回输入 |

## 图与代码的对应关系

- MGSA 的 YAML 参数是阶段序号 1 至 4。前三个阶段对应图中 k=1，最后一个阶段对应 k=2。代码按 1∶1∶2 切分通道，最后一半在前三个阶段直通，在第四阶段使用全局注意力。图中的 LFA、MGA 对应代码的 `Conv`、`MRLA`，保留这两个属性名便于加载旧权重。
- GEA 的输出为 `x + gate * (out + lepe)`。原有的 LWGA、SCAM 和 SCAM_new 仍作为独立实验保留。

## FPD 的三条分支

输入先经过 3×3 深度卷积和 1×1 逐点卷积。三条分支共享这一输出，每条分支保留 C 个通道，高宽各减半。

1. 池化分支先做 MaxPool，再做 BlurPool。图中两层都标了步长 2，连续执行会让高宽各缩至四分之一。为与其余两路对齐，实现沿用 MaxPool 步长 1、BlurPool 步长 2。
2. 多尺度分支并行执行步长 2 的 3×3 和 5×5 深度卷积。两路拼接后经 1×1 卷积、BN 和 GELU，再用 ECA 做通道加权。ECA 的一维卷积核大小随通道数调整。
3. SPD-Conv 分支复用项目的 `Focus` 操作，将 2×2 邻域的四个空间位置重排到通道维，再用步长 1 的 1×1 卷积、BN 和 SiLU 将 4C 个通道压回 C。

三路按上述顺序拼接，再用 1×1 卷积将 3C 个通道映射到指定输出通道数。若输入高或宽为奇数，新版会先在下侧或右侧补一行或一列零。

## 新旧配置与权重

| 用途 | 三分支 FPD | 双分支 FPDLegacy |
| --- | --- | --- |
| 完整 YOLO-MFG | [yolo11-MFG.yaml](cfg/models/addv11/yolo11-MFG.yaml) | [yolo11-MFG-legacy.yaml](cfg/models/addv11/yolo11-MFG-legacy.yaml) |
| 仅替换下采样模块 | [yolo11-FPD.yaml](cfg/models/addv11/yolo11-FPD.yaml) | [yolo11-FPD-legacy.yaml](cfg/models/addv11/yolo11-FPD-legacy.yaml) |

旧版 `FPDLegacy` 保留 CoordAttention、两路拼接顺序和参数名。复现原实验可用 `YOLO("yolo11n-MFG-legacy.yaml")` 或直接加载对应的旧版整模型权重。旧类名 `FID` 和包含 `FID` 的历史配置别名仍使用双分支实现。若手工维护了上一版 YAML，可将其中的 `FPD` 改为 `FPDLegacy` 来指定旧结构。

使用 `YOLO("yolo11n-MFG.yaml")` 构建新版。若用旧权重初始化，只能迁移名称和形状匹配的参数。ECA、SPD-Conv 以及输入从 2C 改为 3C 的融合卷积权重需要训练。
