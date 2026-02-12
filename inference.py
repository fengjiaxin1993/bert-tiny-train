import os
import time

import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from datasets import Dataset
import warnings

import config

warnings.filterwarnings("ignore")


# ====================== 5. CPU推理测试（bert-tiny） ======================
def load_bert_tiny_for_cpu_inference(model_dir=config.SAVE_MODEL_DIR):
    """加载bert-tiny模型，纯CPU推理"""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=config.NUM_LABELS,
        torch_dtype=torch.float32  # CPU下float32比float16更快
    )
    model.eval()
    # PyTorch 2.0+编译模型，CPU推理再提速
    # model = torch.compile(model)
    return tokenizer, model


def predict_bert_tiny(text, tokenizer, model):
    """bert-tiny CPU推理（极快）"""
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=config.MAX_SEQ_LENGTH,
        padding="max_length",
        return_tensors="pt"
    )
    with torch.no_grad():
        outputs = model(**inputs)
        pred_label = torch.argmax(outputs.logits, dim=1).item()
        pred_prob = torch.softmax(outputs.logits, dim=1).max().item()
    return {"label": pred_label, "confidence": round(pred_prob, 4)}


# ====================== 主函数 ======================
if __name__ == "__main__":
    # CPU推理测试
    start_time = time.time()
    tokenizer, model = load_bert_tiny_for_cpu_inference()
    test_text = "未针对被测系统密码技术进行安全防护设计。"
    result = predict_bert_tiny(test_text, tokenizer, model)
    end_time = time.time()
    print(f"\n推理结果：{result}\n cost time {end_time - start_time} sec")