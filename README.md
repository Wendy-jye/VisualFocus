# VisualFocus

**静态图像视觉注意力预测与双图对比 · Visual Attention Prediction**

同一张照片，改变色调后，视觉重心会移向哪里？同一组图文元素，调整排版后，标题和主体哪个更突出？

VisualFocus 支持三种预训练模型，可并排展示两版图片的原图、预测热力图和局部色彩差异，帮助创作者判断画面重点是否符合设计意图。

## 模型选型实验

在 [Toronto 眼动数据集](https://www-sop.inria.fr/members/Neil.Bruce/eyetrackingdata.zip) 的 120 张图片上，比较三种模型的预测表现与推理速度。作为参照，中心基线使用固定的高斯分布，始终给画面中央更高的预测值，用来衡量仅凭位置偏好能获得的分数。

| 模型 | 平均 NSS ↑ | 单图 CPU 推理耗时中位数 ↓ |
| --- | ---: | ---: |
| DeepGaze IIE | **2.3411** | 960.5 ms |
| UNISAL | 2.1632 | **54.3 ms** |
| TranSalNet_Res | 2.1046 | 489.7 ms |
| 中心基线 | 1.1932 | — |

这轮测试中，DeepGaze IIE 在真实注视点上的平均得分最高，UNISAL 推理最快。结果只适用于本次测试条件，尚不能判断哪个模型更适合海报或封面。

<details>
<summary>评测方法与复现</summary>

NSS（Normalized Scanpath Saliency，归一化扫描路径显著性）衡量真实注视位置的预测强度高出整图均值多少个标准差。使用 `origfixdata.mat` 中的二值注视位置，同一像素只计一次。每图单独标准化和评分，再对 120 张图等权平均。

运行环境为 Windows、Python 3.13.5、PyTorch CPU，使用 4 个计算线程。每个模型预热一次，计时包含模型输入处理与预测图恢复，不含读图、加载权重和网页渲染。DeepGaze IIE 使用 MIT1003 中心先验，另外两种模型沿用各自的静态推理流程。IIE 后续单独补测，耗时来自不同批次，仅供参考。

准备全部模型后，将 Toronto 原始压缩包保存为 `F:/VisualFocus/toronto.zip`，运行 [benchmark_toronto.py](benchmark_toronto.py)，输出同目录下的 `toronto_iie_nss.csv`。其他目录可修改脚本中的 root。评测只使用原始模型预测，未评估色彩合并效果。

</details>

## 预测亮点与色彩对比

当局部色彩反差明显时，模型是否也会在相同位置预测出较高的注视密度？为了让两种信号可以直接对照，VisualFocus 分别标出模型预测的热点和色彩突出的区域。

- **AI highlights（预测亮点）** 提取模型预测值在局部集中的区域。程序先寻找峰值，再用分水岭算法分离相邻热点。
- **Color highlights（色彩亮点）** 比较区域与周围的饱和度和明度，两个维度权重相同，不计色相。关闭色彩分析后仍可查看模型预测。

### 如何阅读综合结果

**Combined（综合亮点）** 用金色标出预测亮点，用青色标出色彩亮点，两者匹配时用紫色标出合并区域。交集覆盖较小区域至少 45% 时，优先合并重叠率最高的配对。页面按 Share 降序展示前四个亮点，完整结果保留在分类页。

| 指标 | 如何理解 |
| --- | --- |
| Attention（注意力对比度） | 区域内的平均预测强度比周围高多少。小区域也可能很突出。 |
| Color（色彩对比度） | 区域与周围在饱和度、明度上相差多少。与 Attention 分开解读。 |
| Share（预测占比） | 轮廓内预测值占全图预测总量的比例。只来自模型热力图，不加入色彩分数，也不代表观看人数比例。 |

紫色区域的 Attention 和 Color 分别取两个原始区域对应分数的平均值。Share 按合并后的范围计算，交集只计一次。

打开 **Original & heatmap（原图与热力图）** 可同时查看两版原图和对应叠加图。每张图独立着色。

## 本地体验

以下以 UNISAL 为例。安装 [Python 依赖](requirements.txt)，按 [UNISAL 准备说明](UNISAL.md) 配置模型目录。Windows PowerShell 示例中的路径请替换为实际解压目录。

```powershell
python -m pip install -r requirements.txt
$env:VF_UNISAL = "D:\models\unisal"
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8517
```

打开[本地页面](http://127.0.0.1:8517/)，选择 UNISAL 后上传图片。

<details>
<summary>其他模型与本地资源</summary>

- [DeepGaze IIE](https://github.com/matthias-k/DeepGaze) 使用 [prepare_iie.py](prepare_iie.py) 下载指定版本的网络定义、权重和中心先验，并校验文件。运行前可设置 `VF_IIE` 指向可写目录，默认 `F:/VisualFocus/models`。准备脚本和网页需使用同一目录。
- [TranSalNet_Res](https://github.com/LJOVO/TranSalNet/tree/a2aba83e3b8f54c47b712511bf4f515f236326ed) 需要额外准备本地适配文件。将 `VF_TRANSALNET` 指向模型根目录，权重保存为该目录下的 `res.pth`。保留官方源码解压目录 `TranSalNet-a2aba83e3b8f54c47b712511bf4f515f236326ed`，在其中复制 `TranSalNet_Res.py` 为 `static_res.py`。移除未使用的 pandas 和 torchvision 导入，将两个 utils 导入改为 `from .utils import resnet` 和 `from .utils.TransformerEncoder import Encoder`，并把 resnet50 的 pretrained 设为 False。完整权重由 [加载模块](transalnet_static.py) 读取。
- `start.cmd` 使用开发机的固定路径。其他环境请使用上面的启动命令。

</details>

## 使用边界与来源

模型预测的是群体可能的注视分布，无法测量某位观看者的实际眼动。亮点轮廓不等于物体边界，评分也无法直接推断审美偏好或点击率。

本项目用于个人学习、模型评测与作品展示。

本仓库不附带第三方权重、眼动数据集或样本照片。使用外部资源前请分别核对代码、权重与数据的授权范围。相关说明见 [UNISAL](https://github.com/rdroste/unisal)、[TranSalNet](https://github.com/LJOVO/TranSalNet) 和 [DeepGaze 许可讨论](https://github.com/matthias-k/DeepGaze/issues/15)。
