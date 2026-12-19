# TorqueLab | 单目视频关节力矩估计

基于 TMM V5 柱状图版及补充材料独立编写的 PyTorch 参考实现。覆盖缓存特征到力矩的学习流程。未提供原作者权重、原始数据、3DMPPE-PoseNet、GRF-MV 或 OpenSim 渲染器。示例图结构、轨迹、视觉特征和力矩均为合成数据，不能作为论文精度证据。

## 快速验证

在本目录使用 Python 3.10，先安装依赖。已测试 PyTorch 2.0.0 CPU、NumPy 1.26.3。

    python -m pip install -r requirements.txt
    python verify.py

已有依赖可以直接运行第二行。verify.py 在临时目录运行四项单元测试和一次 11 目标完整规模模型训练、保存、加载及测试。结束后自动清理。测试包括因果性、能量梯度、已知做功、7 目标训练和受试者泄漏检测。旧 PyTorch 可能提示 TypedStorage 弃用警告。

## 保留数据和权重

在有写权限的目录运行以下命令。也可将 demo、runs/model.pt 和 metrics.json 改为可写绝对路径。仅加载自己生成或可信的权重。

    python make_demo.py --root demo --targets 11
    python train.py --root demo --epochs 1 --batch 2 --stride 16 --out runs/model.pt
    python evaluate.py --root demo --checkpoint runs/model.pt --output metrics.json

example_metrics.json 为上述配置下的一次合成数据输出。使用 --targets 7 可在另一空目录生成 7 目标样例。--small 用于快速调试。真实数据请跳过 make_demo，分数据集独立训练。

    python train.py --root VID --device cuda --epochs 200 --batch 32 --out runs/vid.pt
    python evaluate.py --root VID --checkpoint runs/vid.pt --device cuda --output vid.json

## 数据与网络

data.py 读取 ROOT/train/*.npz 和 ROOT/test/*.npz。一个文件一个连续试次，时间同步、无缺帧，按受试者分割。训练窗长默认 16、步长 1，不跨文件。每个试次至少 16 帧。当前实现预加载到内存，较大视频请先缓存紧凑特征。F 为帧数，J 为姿态点数，D 为目标自由度数。

|NPZ 字段|形状|约定|
|---|---|---|
|subject, mass|两个标量|全局唯一受试者编号字符串，同一人各试次相同；质量 kg|
|graph, targets|J×J, D|非负对称骨架邻接矩阵，整数目标索引从零开始，顺序与标签一致|
|xyz, uv|F×J×3, F×J×2|冻结姿态模型输出，3D 米，2D 按对应特征图归一化到 [0,1]，顺序 x,y|
|visual|F×H×W×C|冻结网络输出的逐帧特征，批内分辨率相同|
|tau|F×D|每目标标量净力矩，N·m，测试时仅用于评分|
|angle|F×D|训练专用，已展开的关节角，弧度，符号方向与力矩一致|
|delta, external|各 F−1|训练专用，机械能变化和外力做功，J|
|action|F−1|训练专用，每个区间起点的整数动作编号|

输入用普通数值数组和字符串，不允许 pickle。make_demo.py 展示写入方式。真实数据需匹配骨架、坐标系及自由度，不能直接套用示例邻接矩阵。energy.mechanics 可由分段质心位置、质量比例、受试者质量、接触力和足部位置算出两个能量字段。质量比例和为 1，时间步默认 0.01 s，竖直向上为 z，力为 N，位置为 m。应使用同一惯性坐标系。真实分段参数、接触力估计及角度提取由数据预处理提供。

model.py 将视觉特征与 3D 姿态投影到 256 维。TCF 用二维距离偏置检索局部图像信息，再融合归一化解剖图与 128 维动态耦合。MHR 使用 8 头、12 帧因果窗口和相对时滞偏置，共享权重聚合状态及多时滞差分。堆叠 3 个块后由共享 MLP 输出 B×T×D 标准化力矩。推理调用 model(xyz,uv,visual)，物理值为 output * std + mean。

energy.py 在训练试次上按目标计算均值与标准差，再按动作统计有符号归一化残差的中位数和 1.4826 倍 MAD。统计时各原始区间只用一次。按方法部分用起点力矩乘角位移求和。训练使用标准化 MSE + 0.3 × Huber。train.py 使用 AdamW，初始学习率 0.001，50、100 轮后各降十倍。--weight 0 用于去掉能量项的梯度，仍需要训练字段。论文未完全指定的实现选择包括可学习耦合系数初值 0.1、Huber 阈值 1、尺度下限 1e-4、梯度裁剪 5 和 FFN 扩展倍数 4。

evaluate.py 使用试次首窗全部输出，再取后续滑窗最后一帧，每帧计一次。按逐帧逐关节绝对误差除质量计算 mPJE，单位 N·m/kg，输出总体、分关节和分试次指标。异常率按原始 N·m 绝对误差严格超过 5、10、20 的关节帧比例计算。若原评测使用不同阈值单位、采样或聚合方式，需先统一。未实现真实数据多种子统计及论文基线复现。
