import tensorflow as tf
import tf2onnx
import onnx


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


model = tf.keras.models.load_model(
    "/home/spring/hand/hand_save_6fps/model/keypoint_classifier_13cls.hdf5",
    custom_objects={
        "loss": focal_loss(),
        "focal_loss": focal_loss
    }
)

onnx_model, _ = tf2onnx.convert.from_keras(
    model,
    input_signature=(
        tf.TensorSpec((None, 8,42), tf.float32, name="input"),
    ),
    opset=13
)

onnx.save(onnx_model, "/home/spring/hand/hand_save_6fps/model/hand_new.onnx")

print("转换成功")