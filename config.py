MODEL_NAME = r"D:\models\bert-tiny"  # 中文超轻量BERT（仅4M参数）
DATA_PATH = "./data/dbcp.csv"  # 数据集（text+label列）
SAVE_MODEL_DIR = "./train-models"
NUM_LABELS = 11  # 分类类别数，根据你的数据调整
MAX_SEQ_LENGTH = 128  # bert-tiny适配短序列，进一步减少CPU计算量
BATCH_SIZE = 32  # CPU下批量可稍大（内存足够时），提升并行效率
ONNX_DIR = "./onnx_model"  # 转换生成onnx模型的文件
