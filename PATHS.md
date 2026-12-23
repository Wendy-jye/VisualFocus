# 本地资源目录

环境变量优先于项目根目录下的 `.vf-local.json`，未配置时使用下列项目相对路径。README 中的 F 盘路径仅适用于开发机。无需迁移已有模型。

| 环境变量 | 默认目录 | 内容 |
| --- | --- | --- |
| VF_IIE | models/deepgaze_iie | prepare_iie.py 准备的文件 |
| VF_UNISAL | models/unisal/unisal-7f8ca1a7ecb3dbc1bf7fca837cb6186a85ac27d9 | 包含 unisal 和 training_runs 的目录 |
| VF_TRANSALNET | models/transalnet | res.pth 与适配后的源码目录 |
| VF_DATA | data | toronto.zip 和评测结果 |

例如在项目根目录创建 `.vf-local.json`，只覆盖需要的目录。

```json
{
  "VF_DATA": "D:/datasets/toronto",
  "VF_IIE": "D:/models/deepgaze"
}
```

Windows 启动脚本优先读取本地 start.local.cmd，可通过 VF_PYTHON 指定解释器，默认使用 python。两个本地配置文件均由 Git 忽略。
