# train_densenet_mixup_cutmix.py
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet201
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# ----------------------------
# ---------- CONFIG ----------
# ----------------------------
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# Đường dẫn
train_path = r'C:\Users\nguye\Downloads\MalwareClassification\MalwareClassification\malimg_dataset\train'
valid_path = r'C:\Users\nguye\Downloads\MalwareClassification\MalwareClassification\malimg_dataset\validation'
test_path  = r'C:\Users\nguye\Downloads\MalwareClassification\MalwareClassification\malimg_dataset\test'

# Hyperparameters
IMG_SIZE = (256, 256)   # nếu OOM -> đổi thành (224,224)
BATCH_SIZE = 32
EPOCHS_STAGE1 = 10
EPOCHS_STAGE2 = 40
LR_INIT = 1e-4
LR_FINE = 5e-6
MIX_PROB = 0.7   # tỉ lệ áp dụng mixup/cutmix trên mỗi sample
ALPHA = 0.2      # tham số Beta cho mix/cutmix
TTA_STEPS = 5
MIXED_PRECISION = False  # bật nếu muốn (nó có thể tăng tốc nếu GPU và driver hỗ trợ)

# ----------------------------
# Optional: mixed precision
# ----------------------------
if MIXED_PRECISION:
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy('mixed_float16')
        print("Mixed precision enabled.")
    except Exception as e:
        print("Couldn't enable mixed precision:", e)
        MIXED_PRECISION = False

# ----------------------------
# GPU memory growth (optional)
# ----------------------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception as e:
        print("GPU memory setup error:", e)

print("GPUs:", tf.config.list_physical_devices('GPU'))

# ----------------------------
# Data generators (base)
# ----------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.1,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen_base = train_datagen.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=SEED
)

val_gen = val_datagen.flow_from_directory(
    valid_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_gen = test_datagen.flow_from_directory(
    test_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

num_classes = train_gen_base.num_classes
print("Số lớp:", num_classes)

# ----------------------------
# Mixup & CutMix utilities
# ----------------------------
def sample_beta_distribution(alpha, size=1):
    """Sample from Beta distribution via two Gammas (returns array of length size)."""
    gamma_1 = np.random.gamma(alpha, 1.0, size)
    gamma_2 = np.random.gamma(alpha, 1.0, size)
    return gamma_1 / (gamma_1 + gamma_2)

def mixup_pair(x1, y1, x2, y2, alpha=ALPHA):
    lam = float(sample_beta_distribution(alpha, 1)[0])
    x = lam * x1 + (1.0 - lam) * x2
    y = lam * y1 + (1.0 - lam) * y2
    return x, y

def cutmix_pair(x1, y1, x2, y2, alpha=ALPHA):
    lam = float(sample_beta_distribution(alpha, 1)[0])
    h, w = x1.shape[0], x1.shape[1]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)

    # random center
    cx = np.random.randint(0, w)
    cy = np.random.randint(0, h)

    x1_copy = x1.copy()

    x1_y1 = max(0, cy - cut_h // 2)
    x1_y2 = min(h, cy + cut_h // 2)
    x1_x1 = max(0, cx - cut_w // 2)
    x1_x2 = min(w, cx + cut_w // 2)

    # copy patch from x2 to x1_copy
    x1_copy[x1_y1:x1_y2, x1_x1:x1_x2, :] = x2[x1_y1:x1_y2, x1_x1:x1_x2, :]

    # recalc lambda based on the area actually cut
    cut_area = (x1_y2 - x1_y1) * (x1_x2 - x1_x1)
    lam_adjusted = 1.0 - (cut_area / (h * w))
    y = lam_adjusted * y1 + (1.0 - lam_adjusted) * y2
    return x1_copy, y

def mixup_cutmix_generator(base_generator, mix_prob=MIX_PROB):
    """Custom generator returning batches with mixup/cutmix applied."""
    while True:
        x_batch, y_batch = next(base_generator)
        batch_size = x_batch.shape[0]

        # create partner indices inside the batch
        indices = np.random.permutation(batch_size)
        x_batch_partner = x_batch[indices]
        y_batch_partner = y_batch[indices]

        x_out = np.empty_like(x_batch)
        y_out = np.empty_like(y_batch)

        for i in range(batch_size):
            if random.random() < mix_prob:
                if random.random() < 0.5:
                    xi, yi = mixup_pair(x_batch[i], y_batch[i], x_batch_partner[i], y_batch_partner[i])
                else:
                    xi, yi = cutmix_pair(x_batch[i], y_batch[i], x_batch_partner[i], y_batch_partner[i])
            else:
                xi, yi = x_batch[i], y_batch[i]
            x_out[i] = xi
            y_out[i] = yi

        yield x_out, y_out

# Replace train_gen with custom generator that yields augmented batches
train_gen = mixup_cutmix_generator(train_gen_base, mix_prob=MIX_PROB)

# ----------------------------
# Class weights
# ----------------------------
labels = train_gen_base.classes
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(labels), y=labels)
class_weights_dict = dict(enumerate(class_weights))
print("Class weights:", class_weights_dict)

# ----------------------------
# Build model (DenseNet201)
# ----------------------------
base_model = DenseNet201(weights='imagenet', include_top=False, input_shape=(*IMG_SIZE, 3))
base_model.trainable = False  # stage 1: freeze

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = Dropout(0.5)(x)
preds = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=preds)

# Compile stage 1
model.compile(
    optimizer=Adam(learning_rate=LR_INIT),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy']
)

# Callbacks for stage 1
callbacks_stage1 = [
    EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss', verbose=1),
    ReduceLROnPlateau(patience=3, factor=0.5, monitor='val_loss', verbose=1),
    ModelCheckpoint('best_model_stage1.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
]

print(">>> Stage 1: training top layers with base frozen")
history_stage1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_STAGE1,
    steps_per_epoch=len(train_gen_base),  # đảm bảo 1 epoch = số batch gốc
    class_weight=class_weights_dict,
    callbacks=callbacks_stage1,
    verbose=1
)

# ----------------------------
# Fine-tune: unfreeze deeper layers
# ----------------------------
base_model.trainable = True
num_layers = len(base_model.layers)
freeze_until = int(num_layers * 0.65)  # giữ 65% đầu frozen, unfreeze phần cuối (~35%)
for i, layer in enumerate(base_model.layers):
    layer.trainable = True if i >= freeze_until else False

print(f"Unfreezing layers from {freeze_until} / {num_layers} (trainable last {num_layers - freeze_until})")

# Recompile with smaller LR
model.compile(
    optimizer=Adam(learning_rate=LR_FINE),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy']
)

callbacks_stage2 = [
    EarlyStopping(patience=8, restore_best_weights=True, monitor='val_loss', verbose=1),
    ReduceLROnPlateau(patience=4, factor=0.5, monitor='val_loss', verbose=1),
    ModelCheckpoint('best_model_stage2.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
]

print(">>> Stage 2: fine-tuning deeper layers")
history_stage2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_STAGE2,
    steps_per_epoch=len(train_gen_base),
    class_weight=class_weights_dict,
    callbacks=callbacks_stage2,
    verbose=1
)

# Save final model
model.save('final_densenet_mixup_cutmix.h5')
print("Saved final_densenet_mixup_cutmix.h5")

# ----------------------------
# Combine histories & Plot
# ----------------------------
def combine_histories(h1, h2):
    out = {}
    for k in set(list(h1.history.keys()) + list(h2.history.keys())):
        out[k] = h1.history.get(k, []) + h2.history.get(k, [])
    return out

full_hist = combine_histories(history_stage1, history_stage2)

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(full_hist['accuracy'], label='train_acc')
plt.plot(full_hist['val_accuracy'], label='val_acc')
plt.title('Accuracy')
plt.legend()
plt.subplot(1,2,2)
plt.plot(full_hist['loss'], label='train_loss')
plt.plot(full_hist['val_loss'], label='val_loss')
plt.title('Loss')
plt.legend()
plt.tight_layout()
plt.savefig('training_curves.png')
plt.show()

# ----------------------------
# Predict with TTA
# ----------------------------
def predict_tta(model, base_test_generator, tta_steps=TTA_STEPS):
    """Predict using Test Time Augmentation.
       Recreate a small random-transform generator each step and average probabilities."""
    test_dir = base_test_generator.directory
    preds_list = []
    for s in range(tta_steps):
        tta_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=10,
            width_shift_range=0.05,
            height_shift_range=0.05,
            zoom_range=0.05,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        tta_gen = tta_datagen.flow_from_directory(
            test_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            shuffle=False,
            seed=SEED + s
        )
        p = model.predict(tta_gen, verbose=1)
        preds_list.append(p)
    preds = np.mean(np.stack(preds_list, axis=0), axis=0)
    return preds

print(">>> Evaluating with TTA ...")
y_pred_proba = predict_tta(model, test_gen, tta_steps=TTA_STEPS)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = test_gen.classes
acc = np.mean(y_pred == y_true)
print(f"TTA Test Accuracy: {acc * 100:.2f}%")

# Confusion matrix & report
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10,8))
labels_list = list(test_gen.class_indices.keys())
sns.heatmap(cm, annot=False, fmt='d', xticklabels=labels_list, yticklabels=labels_list, cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.savefig('confusion_matrix.png')
plt.show()

print(classification_report(y_true, y_pred, target_names=labels_list))

# Final evaluation (no TTA) for comparison
loss_no_tta, acc_no_tta = model.evaluate(test_gen, verbose=1)
print(f"Test accuracy (no TTA): {acc_no_tta * 100:.2f}%, loss: {loss_no_tta:.4f}")
