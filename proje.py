import os
import shutil
import random
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
import matplotlib.pyplot as plt
import pathlib

# ==========================================
# 1. VERİ SETİNİ İNDİRME VE HAZIRLAMA (Kaggle Olmadan Doğrudan İndirme)
# ==========================================
print("Caltech UCSD Kuş Türleri Veri Seti doğrudan internetten indiriliyor (Yaklaşık 1 GB)...")
dataset_url = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
data_path = tf.keras.utils.get_file(origin=dataset_url,
                                   extract=True,
                                   fname="CUB_200_2011.tgz")

base_dir_1 = pathlib.Path(data_path).parent / 'CUB_200_2011_extracted' / 'CUB_200_2011' / 'images'
base_dir_2 = pathlib.Path(data_path).parent / 'CUB_200_2011.tgz_extracted' / 'CUB_200_2011' / 'images'
base_dir_3 = pathlib.Path(data_path).parent / 'CUB_200_2011' / 'images'

if os.path.exists(base_dir_1):
    base_dir = base_dir_1
elif os.path.exists(base_dir_2):
    base_dir = base_dir_2
else:
    base_dir = base_dir_3
subset_dir = "subset_dataset"
num_classes = 100

# Eğer alt veri seti yoksa veya içi boşsa oluşturalım
if not os.path.exists(subset_dir) or len(os.listdir(subset_dir)) < num_classes:
    print(f"Orijinal veri setinden rastgele {num_classes} kuş türü seçiliyor...")
    if os.path.exists(subset_dir):
        shutil.rmtree(subset_dir)
    os.makedirs(subset_dir, exist_ok=True)
    
    # Tüm sınıfları al
    all_classes = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    random.seed(42)
    selected_classes = random.sample(all_classes, min(num_classes, len(all_classes)))
    
    # Seçilenleri subset klasörüne kopyala
    for cls in selected_classes:
        src_cls_path = os.path.join(base_dir, cls)
        dst_cls_path = os.path.join(subset_dir, cls)
        shutil.copytree(src_cls_path, dst_cls_path)
    print("Alt veri seti oluşturuldu!")

IMG_SIZE = (64, 64)
BATCH_SIZE = 32

print("Veriler Yükleniyor...")
# Veri setinde ayrı train/test klasörü olmadığı için %80 Eğitim, %20 Test olarak otomatik ayırıyoruz.
train_ds = tf.keras.utils.image_dataset_from_directory(
    subset_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    subset_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

test_ds = val_ds # Değerlendirme için validation verisini test olarak kullanıyoruz

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

normalization_layer = layers.Rescaling(1./255)

# ==========================================
# YARDIMCI FONKSİYONLAR
# ==========================================
def train_and_evaluate(model, model_name, epochs=10):
    print(f"\n--- {model_name} Eğitimi Başlıyor ---")
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=1)
    
    print(f"\n--- {model_name} Test Seti Değerlendirmesi ---")
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")
    
    return history, test_acc

# ==========================================
# 1. MODEL: 5-Layer Fully Connected NN
# ==========================================
def build_fc_model():
    model = models.Sequential([
        normalization_layer,
        layers.Flatten(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.Dense(256, activation='relu'),
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# ==========================================
# 2. MODEL: 5-Layer CNN (Base)
# ==========================================
def build_cnn_base():
    model = models.Sequential([
        normalization_layer,
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# ==========================================
# 3. MODEL: CNN + Regularization (L2)
# ==========================================
def build_cnn_l2():
    l2_reg = regularizers.l2(0.001)
    model = models.Sequential([
        normalization_layer,
        layers.Conv2D(32, (3, 3), activation='relu', kernel_regularizer=l2_reg, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu', kernel_regularizer=l2_reg),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu', kernel_regularizer=l2_reg),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu', kernel_regularizer=l2_reg),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# ==========================================
# 4. MODEL: CNN + Dropout
# ==========================================
def build_cnn_dropout():
    model = models.Sequential([
        normalization_layer,
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# ==========================================
# 5. MODEL: CNN + Batch Normalization
# ==========================================
def build_cnn_batchnorm():
    model = models.Sequential([
        normalization_layer,
        layers.Conv2D(32, (3, 3), input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(64),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# ==========================================
# 6. MODEL: CNN + Data Augmentation
# ==========================================
data_augmentation = tf.keras.Sequential([
  layers.RandomFlip("horizontal"),
  layers.RandomRotation(0.1),
  layers.RandomZoom(0.1),
])

def build_cnn_augmentation():
    model = models.Sequential([
        data_augmentation,
        normalization_layer,
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# ==========================================
# EĞİTİM VE KIYASLAMA
# ==========================================
if __name__ == "__main__":
    epochs = 50
    histories = {}
    test_accuracies = {}

    models_dict = {
        "1_FC_Neural_Network": build_fc_model(),
        "2_Base_CNN": build_cnn_base(),
        "3_CNN_with_L2_Reg": build_cnn_l2(),
        "4_CNN_with_Dropout": build_cnn_dropout(),
        "5_CNN_with_BatchNorm": build_cnn_batchnorm(),
        "6_CNN_with_Augmentation": build_cnn_augmentation()
    }

    for name, model in models_dict.items():
        hist, t_acc = train_and_evaluate(model, name, epochs=epochs)
        histories[name] = hist
        test_accuracies[name] = t_acc

    # ==========================================
    # SONUÇLARI GÖRSELLEŞTİRME
    # ==========================================
    plt.figure(figsize=(15, 10))

    # Doğruluk (Accuracy) Grafiği
    plt.subplot(2, 1, 1)
    for name, hist in histories.items():
        plt.plot(hist.history['val_accuracy'], label=f"{name}")
    plt.title('Validation Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(loc='lower right')

    # Kayıp (Loss) Grafiği
    plt.subplot(2, 1, 2)
    for name, hist in histories.items():
        plt.plot(hist.history['val_loss'], label=f"{name}")
    plt.title('Validation Loss Comparison')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig('model_comparison.png')
    print("Grafik 'model_comparison.png' olarak kaydedildi.")

    print("\n==========================================")
    print("TEST SETİ DOĞRULUK (ACCURACY) SONUÇLARI:")
    for name, acc in test_accuracies.items():
        print(f"{name}: {acc*100:.2f}%")
    print("==========================================")
