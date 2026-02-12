import os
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

torch.set_num_threads(os.cpu_count())  # 利用所有CPU核心
torch.set_num_interop_threads(1)  # 减少线程切换开销
DEVICE = torch.device("cpu")
print(f"训练设备：{DEVICE}，CPU核心数：{os.cpu_count()}")


# ====================== 1. 数据预处理（适配bert-tiny） ======================
def load_and_preprocess_data(data_path):
    """加载数据并转换为Dataset格式，适配bert-tiny"""
    # 加载CSV数据
    df = pd.read_csv(data_path, sep="\t")
    df = df[["text", "label"]]

    # ========== 核心修复：强化文本清洗 ==========
    # 1. 将所有text转为字符串（处理数字/None等）
    df["text"] = df["text"].astype(str)

    # 2. 过滤空文本、全空格文本、无效字符串（如"nan"/"None"）
    def clean_text(text):
        # 去除首尾空格
        text = text.strip()
        # 过滤空字符串、"nan"、"None"等无效值
        if text in ["", "nan", "NaN", "None", "none"]:
            return ""
        return text

    df["text"] = df["text"].apply(clean_text)
    # 3. 只保留有效文本
    df = df[df["text"] != ""].reset_index(drop=True)
    print(f"有效数据集规模：{len(df)} 条")

    # 划分训练集/测试集
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # 转换为Dataset格式
    train_dataset = Dataset.from_pandas(train_df[["text", "label"]])
    test_dataset = Dataset.from_pandas(test_df[["text", "label"]])

    # 加载bert-tiny的tokenizer（适配小模型）
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    # 解决bert-tiny可能缺少padding token的问题
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token else tokenizer.cls_token

    # 文本编码函数（缩短序列长度，CPU提速）
    def encode_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=config.MAX_SEQ_LENGTH,
            padding="max_length",
            return_attention_mask=True
        )

    # 批量编码（CPU下batched=True提升效率）
    train_encoded = train_dataset.map(encode_function, batched=True, batch_size=100)
    test_encoded = test_dataset.map(encode_function, batched=True, batch_size=100)

    # 设置PyTorch格式
    train_encoded.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )
    test_encoded.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )

    return train_encoded, test_encoded, tokenizer


# ====================== 2. CPU优化的训练参数 ======================
def get_training_args():
    """定义适配CPU的训练参数"""
    training_args = TrainingArguments(
        output_dir="./tmp_train",  # 临时输出目录
        num_train_epochs=5,  # bert-tiny小模型，少轮次即可收敛，减少CPU耗时
        per_device_train_batch_size=config.BATCH_SIZE,  # CPU批量调大，提升并行
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=2,  # 梯度累积，模拟更大批量，提升训练效果
        learning_rate=5e-5,  # bert-tiny学习率可稍高，加速收敛
        warmup_steps=100,  # 减少warmup步数，缩短训练时间
        weight_decay=0.01,
        logging_steps=50,  # 减少日志输出，节省CPU资源
        save_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        fp16=False,  # CPU下关闭混合精度（无效且耗时）
        fp16_full_eval=False,
        disable_tqdm=False,  # 关闭进度条，减少CPU开销
        remove_unused_columns=False,
        push_to_hub=False,
        # CPU训练关键优化：关闭多进程数据加载
        dataloader_num_workers=0,
        dataloader_pin_memory=False
    )
    return training_args


# ====================== 3. 模型训练（纯CPU） ======================
def train_bert_tiny_cpu():
    # 加载预处理数据
    train_encoded, test_encoded, tokenizer = load_and_preprocess_data(config.DATA_PATH)

    # 加载bert-tiny分类模型（适配CPU）
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
        torch_dtype=torch.float32  # CPU下float32比float16更快
    ).to(DEVICE)

    # 解决模型padding token id未设置的问题
    model.config.pad_token_id = tokenizer.pad_token_id

    # 数据整理器（CPU友好）
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="max_length")

    # 评估指标
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, predictions)}

    # 初始化Trainer（CPU适配）
    trainer = Trainer(
        model=model,
        args=get_training_args(),
        train_dataset=train_encoded,
        eval_dataset=test_encoded,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    # 开始CPU训练
    print("开始bert-tiny CPU训练...")
    trainer.train()

    # 评估模型
    eval_results = trainer.evaluate()
    print(f"\n测试集准确率：{eval_results['eval_accuracy']:.4f}")

    # 详细分类报告
    predictions = trainer.predict(test_encoded)
    pred_labels = np.argmax(predictions.predictions, axis=-1)
    true_labels = predictions.label_ids
    print("分类报告：")
    print(classification_report(true_labels, pred_labels))

    # 保存模型（适配后续CPU推理）
    tokenizer.save_pretrained(config.SAVE_MODEL_DIR)
    model.save_pretrained(config.SAVE_MODEL_DIR)
    print(f"\nbert-tiny模型已保存到：{config.SAVE_MODEL_DIR}")

    return model, tokenizer


# ====================== 主函数 ======================
if __name__ == "__main__":
    # 第一步：纯CPU训练bert-tiny模型
    train_bert_tiny_cpu()
