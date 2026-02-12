import os

import onnxruntime as ort
import numpy as np
import time

from transformers import AutoTokenizer

import config

# ====================== ONNX推理配置（CPU优化） ======================
# 关键：设置ONNX Runtime的CPU优化参数
ort_session = ort.InferenceSession(
    f"{config.ONNX_DIR}/model_quantized.onnx",
    # f"{config.ONNX_DIR}/model.onnx",model_quantized.onnx
    providers=["CPUExecutionProvider"],  # 强制CPU
    sess_options=ort.SessionOptions()
)
# 优化1：设置CPU线程数（等于CPU核心数最佳）
ort_session.get_session_options().intra_op_num_threads = os.cpu_count()
ort_session.get_session_options().inter_op_num_threads = 1
# 优化2：启用内存优化
ort_session.get_session_options().enable_mem_pattern = True
ort_session.get_session_options().enable_cpu_mem_arena = True

tokenizer = AutoTokenizer.from_pretrained(config.SAVE_MODEL_DIR)


# ====================== ONNX推理函数 ======================
def predict_onnx(text_list):
    """ONNX Runtime CPU推理（比原生PyTorch快50%-100%）"""
    # 步骤1：批量编码（转为numpy，适配ONNX）
    inputs = tokenizer(
        text_list,
        truncation=True,
        max_length=config.MAX_SEQ_LENGTH,
        padding="max_length",
        return_tensors="np"
    )
    # ONNX输入格式：dict of numpy array
    onnx_inputs = {
        "input_ids": inputs["input_ids"].astype(np.int64),
        "attention_mask": inputs["attention_mask"].astype(np.int64),
        "token_type_ids": inputs["token_type_ids"].astype(np.int64)  # 新增这一行
    }
    # 步骤2：推理（无梯度，纯CPU优化）
    start = time.time()
    outputs = ort_session.run(None, onnx_inputs)
    print(f"ONNX推理耗时（{len(text_list)}条）：{time.time() - start:.2f}s")

    # 步骤3：解析结果
    logits = outputs[0]
    preds = np.argmax(logits, axis=1).tolist()
    probs = np.max(np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True), axis=1).tolist()

    return [
        {"label": pred, "confidence": round(prob, 4)}
        for pred, prob in zip(preds, probs)
    ]


# ====================== 测试对比 ======================
if __name__ == "__main__":
    test_texts = ["经核查，业务应用系统未采用密码技术，无法保证重要业务数据在存储过程中的保密性。"] * 100

    start_time = time.time()
    # ONNX推理
    results = predict_onnx(test_texts)
    end_time = time.time()
    print(f"第一条结果：{results[0]}")
    print(f"cost {end_time - start_time} sec")
