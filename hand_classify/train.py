import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils import class_weight

# 强制不使用GPU（按你的需求保留）
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.config.set_visible_devices([], 'GPU')
tf.get_logger().setLevel('ERROR')

# ====================== 配置 ======================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

dataset_static = '/home/spring/hand/data/21point/all.csv'
dataset_dynamic = '/home/spring/hand/data/21point/wave.csv'

model_save_path = '/home/spring/hand/hand_save_6fps/model/keypoint_classifier_13cls.hdf5'
tflite_save_path = '/home/spring/hand/hand_save_6fps/model/keypoint_classifier_13cls.tflite'

NUM_CLASSES = 13
TIME_STEPS = 8
POINT_COUNT = 21
DIM = 2

# ====================== 统一类别名称（顺序固定，索引 0~12）======================
CLASS_NAMES = [
    "no_gesture", "fist", "like", "middle_finger", "mute", "ok",
    "palm", "peace", "call", "heart", "right", "left", "wave"
]

# ====================== 加载静态手势（0~11） ======================
X_static_raw = np.loadtxt(
    dataset_static, delimiter=',', dtype='float32',
    usecols=list(range(1, POINT_COUNT * DIM + 1))
)
y_static_raw = np.loadtxt(
    dataset_static, delimiter=',', dtype='int32', usecols=(0)
)
X_static_raw = X_static_raw.reshape(-1, POINT_COUNT, DIM)

# ====================== 静态手势数据处理（加噪声） ======================
X_static, y_static = [], []
NOISE_STD = 0.10

for frame, label in zip(X_static_raw, y_static_raw):
    seq = np.tile(frame, (TIME_STEPS, 1, 1))          # (8, 21, 2)
    noise = np.random.normal(0, NOISE_STD, seq.shape).astype(np.float32)
    seq = seq + noise
    X_static.append(seq.reshape(TIME_STEPS, -1))      # (8, 42)
    y_static.append(label)

X_static = np.array(X_static, dtype=np.float32)
y_static = np.array(y_static, dtype=np.int32)

# ====================== 动态手势：按标签分段 + 滑动窗口加载（新） ======================
# 读取 wave.csv，第一列为标签，后面为 21*2 关键点
dynamic_data = np.loadtxt(dataset_dynamic, delimiter=',', dtype='float32')
dynamic_labels = dynamic_data[:, 0].astype(np.int32)                     # 标签列
dynamic_features = dynamic_data[:, 1:1 + POINT_COUNT * DIM].reshape(-1, POINT_COUNT, DIM)  # (帧数, 21, 2)

# 按连续相同标签拆分成片段
segments = []          # 每个元素为 (标签, 关键点序列 ndarray [片段长度, 21, 2])
current_label = dynamic_labels[0]
start_idx = 0
for i in range(1, len(dynamic_labels)):
    if dynamic_labels[i] != current_label:
        segments.append((current_label, dynamic_features[start_idx:i]))
        current_label = dynamic_labels[i]
        start_idx = i
segments.append((current_label, dynamic_features[start_idx:]))   # 最后一段

# 滑动窗口生成样本
X_dynamic, y_dynamic = [], []
STRIDE = 1          # 步长

for label, frames in segments:
    if len(frames) < TIME_STEPS:
        continue    # 片段太短则跳过
    for start in range(0, len(frames) - TIME_STEPS + 1, STRIDE):
        seq = frames[start : start + TIME_STEPS]          # (8, 21, 2)
        X_dynamic.append(seq.reshape(TIME_STEPS, -1))    # (8, 42)
        y_dynamic.append(label)

X_dynamic = np.array(X_dynamic, dtype=np.float32)
y_dynamic = np.array(y_dynamic, dtype=np.int32)

# ====================== 合并数据集 ======================
X_dataset = np.concatenate([X_static, X_dynamic], axis=0)
y_dataset = np.concatenate([y_static, y_dynamic], axis=0)

# ====================== 划分训练/测试集 ======================
X_train, X_test, y_train, y_test = train_test_split(
    X_dataset, y_dataset,
    test_size=0.2, random_state=RANDOM_SEED, stratify=y_dataset
)

print(f"静态样本: {len(X_static)}")
print(f"动态样本: {len(X_dynamic)}")
print(f"训练集形状: {X_train.shape}")
print(f"测试集形状: {X_test.shape}")

# 显示各类别分布
unique, counts = np.unique(y_dataset, return_counts=True)
print("\n【各类别样本数】")
for cls_id, count in zip(unique, counts):
    ratio = count / len(y_dataset) * 100
    print(f"  {cls_id:2d} ({CLASS_NAMES[cls_id]:15s}): {count:5d} ({ratio:5.1f}%)")

# ====================== 类别权重（处理不平衡） ======================
class_weights = class_weight.compute_class_weight(
    'balanced', classes=np.unique(y_train), y=y_train
)
class_weight_dict = dict(enumerate(class_weights))
print("\n【类别权重】")
for cls_id, weight in class_weight_dict.items():
    print(f"  {cls_id:2d} ({CLASS_NAMES[cls_id]:15s}): {weight:.4f}")

# ====================== Focal Loss ======================
def focal_loss(gamma=2.0, alpha=None, num_classes=NUM_CLASSES):
    def loss(y_true, y_pred):
        y_true_flat = tf.reshape(tf.cast(y_true, tf.int32), [-1])
        y_true_onehot = tf.one_hot(y_true_flat, depth=num_classes)
        ce = tf.keras.losses.categorical_crossentropy(y_true_onehot, y_pred)
        pt = tf.reduce_sum(y_true_onehot * y_pred, axis=-1)
        if alpha is not None:
            fl = alpha * tf.pow(1.0 - pt, gamma) * ce
        else:
            fl = tf.pow(1.0 - pt, gamma) * ce
        return tf.reduce_mean(fl)
    return loss

# ====================== SE Attention ======================
def se_block(x, ratio=8):
    channels = x.shape[-1]
    se = layers.GlobalAveragePooling1D()(x)
    se = layers.Dense(channels // ratio, activation='relu')(se)
    se = layers.Dense(channels, activation='sigmoid')(se)
    se = layers.Reshape((1, channels))(se)
    return layers.Multiply()([x, se])

# ====================== Residual Block ======================
def residual_block(x, filters):
    shortcut = x
    x = layers.Conv1D(filters, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv1D(filters, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding='same')(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    x = se_block(x)
    return x

# ====================== 双路分支模型 ======================
def build_model_v3_dual_path(num_classes=13):
    inputs = layers.Input(shape=(TIME_STEPS, POINT_COUNT * DIM))
    
    # 路径1：空间特征
    x1 = layers.Conv1D(64, 3, padding='same')(inputs)
    x1 = layers.BatchNormalization()(x1)
    x1 = layers.ReLU()(x1)
    
    b1 = layers.Conv1D(64, 3, padding='same', activation='relu')(x1)
    b2 = layers.Conv1D(64, 5, padding='same', activation='relu')(x1)
    b3 = layers.Conv1D(64, 7, padding='same', activation='relu')(x1)
    x1 = layers.Concatenate()([b1, b2, b3])
    
    x1 = residual_block(x1, 128)
    x1 = layers.Dropout(0.2)(x1)
    x1 = layers.Flatten()(x1)
    
    # 路径2：时间差分（动态特征）
    diff = layers.Lambda(lambda x: x[:, 1:, :] - x[:, :-1, :])(inputs)
    
    x2 = layers.Conv1D(32, 3, padding='same')(diff)
    x2 = layers.BatchNormalization()(x2)
    x2 = layers.ReLU()(x2)
    x2 = layers.Conv1D(32, 3, padding='same', activation='relu')(x2)
    x2 = layers.Dropout(0.2)(x2)
    x2 = layers.GlobalAveragePooling1D()(x2)
    
    # 特征融合
    x = layers.Concatenate()([x1, x2])
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(inputs, outputs)

# ====================== 构建与编译 ======================
model = build_model_v3_dual_path(NUM_CLASSES)
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=focal_loss(gamma=2.0, alpha=None, num_classes=NUM_CLASSES),
    metrics=['accuracy']
)

# ====================== 回调 ======================
cp_callback = callbacks.ModelCheckpoint(
    model_save_path, monitor='val_accuracy', verbose=1,
    save_best_only=True, mode='max'
)
es_callback = callbacks.EarlyStopping(
    monitor='val_loss', patience=20, verbose=1, restore_best_weights=True
)
lr_callback = callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1
)

# ====================== 训练 ======================
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=128,
    class_weight=class_weight_dict,
    callbacks=[cp_callback, es_callback, lr_callback]
)

# ====================== 训练曲线可视化 ======================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss', fontsize=12)
axes[0].set_title('模型损失曲线', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Accuracy', fontsize=12)
axes[1].set_title('模型准确率曲线', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n【训练摘要】")
print(f"总轮数: {len(history.history['loss'])}")
print(f"最佳验证准确率: {max(history.history['val_accuracy']):.4f}")
print(f"最佳验证准确率出现在第 {np.argmax(history.history['val_accuracy']) + 1} 轮")
print(f"最终训练损失: {history.history['loss'][-1]:.6f}")
print(f"最终验证损失: {history.history['val_loss'][-1]:.6f}")

# ====================== 评估 ======================
model = tf.keras.models.load_model(
    model_save_path,
    custom_objects={'loss': focal_loss()}
)
model.compile(optimizer='adam', loss=focal_loss(), metrics=['accuracy'])

val_loss, val_acc = model.evaluate(X_test, y_test, verbose=1)
print(f"测试集准确率: {val_acc:.4f}")

# ====================== 混淆矩阵（修正类别名称） ======================
def plot_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(14,12))
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.show()
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)
plot_confusion(y_test, y_pred)

# ====================== 导出 TFLite ======================
model.save(model_save_path, include_optimizer=False)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_quant = converter.convert()

with open(tflite_save_path, 'wb') as f:
    f.write(tflite_quant)
print("✅ TFLite 导出完成：", tflite_save_path)

# ====================== TFLite 快速测试 ======================
interpreter = tf.lite.Interpreter(model_path=tflite_save_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

test_sample = np.expand_dims(X_test[0], axis=0).astype(np.float32)
interpreter.set_tensor(input_details[0]['index'], test_sample)
interpreter.invoke()
result = interpreter.get_tensor(output_details[0]['index'])
print("TFLite 预测类别:", np.argmax(result))
print("概率:", np.squeeze(result))