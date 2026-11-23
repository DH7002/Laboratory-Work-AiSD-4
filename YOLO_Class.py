from ultralytics import YOLO
import yaml
import shutil
import os
import random
import matplotlib.pyplot as plt

# НАСТРОЙКА ПУТЕЙ
# Папка с обучающими данными
raw_dir = r"D:\University_Projects\2 курс\AiSD\Laboratory Work(AiSD) 4\Dataset\UAZ_Dataset" 

# Папка с разделённым датасетом
base_dataset_dir = r"D:\University_Projects\2 курс\AiSD\Laboratory Work(AiSD) 4\Dataset\dataset_split"

train_images_dir = os.path.join(base_dataset_dir, "train", "images")
train_labels_dir = os.path.join(base_dataset_dir, "train", "labels")
val_images_dir = os.path.join(base_dataset_dir, "val", "images")
val_labels_dir = os.path.join(base_dataset_dir, "val", "labels")

for p in [train_images_dir, train_labels_dir, val_images_dir, val_labels_dir]:
    os.makedirs(p, exist_ok=True)

# РАЗДЕЛЕНИЕ НА TRAIN И VAL
if not os.listdir(train_images_dir):
    print("Разделяем датасет на Train (80%) и Val (20%)")
    all_images = [f for f in os.listdir(os.path.join(raw_dir, "images")) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    random.seed(42)
    random.shuffle(all_images)
    
    split_idx = int(len(all_images) * 0.8)
    train_imgs = all_images[:split_idx]
    val_imgs = all_images[split_idx:]
    
    # Копируем train
    for img in train_imgs:
        lbl = os.path.splitext(img)[0] + ".txt"
        shutil.copy(os.path.join(raw_dir, "images", img), os.path.join(train_images_dir, img))
        if os.path.exists(os.path.join(raw_dir, "labels", lbl)):
            shutil.copy(os.path.join(raw_dir, "labels", lbl), os.path.join(train_labels_dir, lbl))
            
    # Копируем val
    for img in val_imgs:
        lbl = os.path.splitext(img)[0] + ".txt"
        shutil.copy(os.path.join(raw_dir, "images", img), os.path.join(val_images_dir, img))
        if os.path.exists(os.path.join(raw_dir, "labels", lbl)):
            shutil.copy(os.path.join(raw_dir, "labels", lbl), os.path.join(val_labels_dir, lbl))
    print("Датасет успешно разделён")
else:
    print("Датасет уже разделён")

# ЭКСПЕРИМЕНТ С ПОДВЫБОРКАМИ
all_train_images = sorted(os.listdir(train_images_dir))

random.seed(42)
random.shuffle(all_train_images)

subset_sizes = [1, 20, 50, 100, 150, 200]
map50_scores = []

for size in subset_sizes:
    subset_dir = os.path.abspath(f"dataset_subset_{size}")
    sub_train_img = os.path.join(subset_dir, "train", "images")
    sub_train_lbl = os.path.join(subset_dir, "train", "labels")
    os.makedirs(sub_train_img, exist_ok=True)
    os.makedirs(sub_train_lbl, exist_ok=True)

    # Копируем нужное количество фото
    for img_name in all_train_images[:size]:
        base_name = os.path.splitext(img_name)[0]
        lbl_name = base_name + ".txt"

        shutil.copy(os.path.join(train_images_dir, img_name), os.path.join(sub_train_img, img_name))
        if os.path.exists(os.path.join(train_labels_dir, lbl_name)):
            shutil.copy(os.path.join(train_labels_dir, lbl_name), os.path.join(sub_train_lbl, lbl_name))

    # Создаем YAML
    yaml_path = os.path.join(subset_dir, "data.yaml")
    data_config = {
        "train": sub_train_img,
        "val": val_images_dir,
        "names": {
            0: "uaz",
            1: "other"
        }
    }

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_config, f, allow_unicode=True)

    # Инициализируем модель заново для каждой подвыборки
    model = YOLO('yolov8s.pt')

    results = model.train(
        data=yaml_path,
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,         
        workers=0,
        amp=True,
        freeze=10,
        flipud=0.0,
        fliplr=0.5,
        project=f"train_{size}",
        exist_ok=True
    )

    best_map50 = results.results_dict['metrics/mAP50(B)'] * 100
    map50_scores.append(best_map50)
    print(f"Результат для {size} фото: mAP50 = {best_map50:.2f}%")

# ПОСТРОЕНИЕ ГРАФИКА
plt.figure(figsize=(8,5))
plt.plot(subset_sizes, map50_scores, marker='o', linewidth=2, markersize=8, color='Red')

plt.title("Зависимость mAP50 от размера обучающей выборки", fontsize=12, fontweight='bold')
plt.xlabel("Количество изображений в обучающей выборке (шт.)", fontsize=11)
plt.ylabel("mAP50, %", fontsize=11)

plt.xticks(subset_sizes)
plt.ylim(0, 105)
plt.grid(True, linestyle='--', alpha=0.6)

for x, y in zip(subset_sizes, map50_scores):
    plt.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig("learning_curve_uaz.png", dpi=300)
plt.show()