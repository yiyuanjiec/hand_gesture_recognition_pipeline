import tensorflow as tf
import tf2onnx
import onnx


HDF5_PATH = "/home/spring/hand/hand_classify/model/keypoint_classifier_rock.hdf5"
ONNX_PATH = "/home/spring/hand/hand_classify/model/keypoint_classifier_rock_logits.onnx"

NUM_CLASSES = 13
FEATURES = 42


def focal_loss(gamma=2.0, alpha=0.25, num_classes=13):
    def loss(y_true, y_pred):
        y_true_flat = tf.reshape(tf.cast(y_true, tf.int32), [-1])
        y_true_onehot = tf.one_hot(y_true_flat, depth=num_classes)

        ce = tf.keras.losses.categorical_crossentropy(
            y_true_onehot, y_pred
        )

        pt = tf.reduce_sum(y_true_onehot * y_pred, axis=-1)

        fl = alpha * tf.pow(1.0 - pt, gamma) * ce

        return tf.reduce_mean(fl)

    return loss


# ====================== 加载原始 hdf5 模型 ======================
model = tf.keras.models.load_model(
    HDF5_PATH,
    custom_objects={
        "loss": focal_loss(),
        "focal_loss": focal_loss
    }
)

print("原模型结构：")
model.summary()


# ====================== 检查最后一层 ======================
last_layer = model.layers[-1]

print("\n最后一层信息：")
print("name:", last_layer.name)
print("class:", last_layer.__class__.__name__)
print("activation:", getattr(last_layer, "activation", None))

if not isinstance(last_layer, tf.keras.layers.Dense):
    raise ValueError("原模型最后一层不是 Dense，不能直接按 Dense 去掉 softmax。请检查 model.summary()。")

if last_layer.units != NUM_CLASSES:
    raise ValueError(f"最后一层输出类别数是 {last_layer.units}，但 NUM_CLASSES={NUM_CLASSES}，请检查。")


# ====================== 构建不带 softmax 的 logits 模型 ======================
# 原模型倒数第二层输出
x = model.layers[-2].output

# 新建无 softmax 的 Dense 层
logits_output = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation=None,
    name="logits"
)(x)

logits_model = tf.keras.Model(
    inputs=model.input,
    outputs=logits_output
)


# ====================== 复制最后一层 Dense 权重 ======================
# 原最后一层 Dense 的权重包括 kernel 和 bias
last_weights = last_layer.get_weights()

# 新 logits 层复制原 softmax Dense 层的权重
logits_model.get_layer("logits").set_weights(last_weights)


print("\n不带 softmax 的模型结构：")
logits_model.summary()


# ====================== 导出 ONNX ======================
onnx_model, _ = tf2onnx.convert.from_keras(
    logits_model,
    input_signature=(
        tf.TensorSpec((1, 1, 1, FEATURES), tf.float32, name="input"),
    ),
    opset=11
)

onnx.save(onnx_model, ONNX_PATH)

print(f"\n转换成功，已导出不带 softmax 的 ONNX：{ONNX_PATH}")