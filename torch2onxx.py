# torch模型转换为onnx
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path
from onnxruntime.quantization import quantize_dynamic, QuantType
import config


# torch模型转换成onnx模型
def torch2onnx():
    # 1. 加载原始模型和tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.SAVE_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.SAVE_MODEL_DIR
    )
    model.eval()

    # 2. 导出ONNX模型（Transformers内置工具）
    from transformers.onnx import export, FeaturesManager

    # 定义导出配置
    feature = "sequence-classification"
    model_kind, model_onnx_config = FeaturesManager.check_supported_model_or_raise(model, feature=feature)
    onnx_config = model_onnx_config(model.config)
    # 导出ONNX模型
    export(
        preprocessor=tokenizer,
        model=model,
        config=onnx_config,
        opset=14,  # 高opset支持更多优化
        output=Path(config.ONNX_DIR) / "model.onnx",
        device="cpu"
    )
    print(f"ONNX模型已导出到：{config.ONNX_DIR}")


# onnx 模型转换成量化模型
def onnx2int8():
    # 1. 量化ONNX模型（动态量化，无需校准集，CPU友好）
    quantize_dynamic(
        model_input=f"{config.ONNX_DIR}/model.onnx",
        model_output=f"{config.ONNX_DIR}/model_quantized.onnx",
        weight_type=QuantType.QUInt8,  # 权重量化为uint8
        per_channel=False,  # CPU下关闭通道量化，提速
        reduce_range=True  # 减少量化范围，提升精度
    )
    print("量化后的ONNX模型已保存")

onnx2int8()