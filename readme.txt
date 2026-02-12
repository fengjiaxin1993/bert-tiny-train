## 1.python项目环境配置

### 1.1 环境安装
conda create -n torch-2.1.0 python=3.11
conda activate torch-2.1.0
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple/
or
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/


## 2. 项目介绍
主要完成 文本分类模型的训练，推理
训练需要进一步优化
推理优化路径 -> onnx -> onnx & int8量化模型
train.py # 训练模型
inference.py # 模型推理
torch2onxx.py : torch模型转换成onnx模型
onnx_inference.py : onnx模型推理代码