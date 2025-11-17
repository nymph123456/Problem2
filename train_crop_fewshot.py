import os
import random
import argparse
import tensorflow as tf
import csv

def list_images(data_dir):
    classes = []
    mapping = {}
    for name in sorted(os.listdir(data_dir)):
        p = os.path.join(data_dir, name)
        if os.path.isdir(p):
            classes.append(name)
    for i, c in enumerate(classes):
        cls_dir = os.path.join(data_dir, c)
        files = []
        for root, _, fns in os.walk(cls_dir):
            for fn in fns:
                if fn.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    files.append(os.path.join(root, fn))
        files.sort()
        mapping[c] = files
    return classes, mapping

def find_labels_file(data_dir):
    base = os.path.dirname(data_dir.rstrip("/"))
    candidates = [
        os.path.join(base, "labels.csv"),
        os.path.join(base, "train_labels.csv"),
        os.path.join(base, "train.txt"),
        os.path.join(base, "train_list.txt"),
        os.path.join(base, "train_list.json"),
        os.path.join(base, "labels.txt"),
        os.path.join(base, "AgriculturalDisease_train_annotations.csv"),
        os.path.join(base, "AgriculturalDisease_train_annotations.json"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None

def list_images_with_labels(data_dir, labels_file):
    classes = []
    mapping = {}
    items = []
    if labels_file.endswith(".json"):
        import json
        with open(labels_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        base = os.path.dirname(data_dir.rstrip("/"))
        def _get(obj, keys):
            for k in keys:
                if isinstance(obj, dict) and k in obj:
                    return obj[k]
            return None
        iterable = data if isinstance(data, list) else data.get("annotations", [])
        for obj in iterable:
            img = _get(obj, ["image", "image_id", "img", "path", "file_name"]) or ""
            label = _get(obj, ["label", "class", "disease_class", "category", "cls"]) 
            if img == "" or label is None:
                continue
            if isinstance(label, int):
                label = str(label)
            img = str(img).replace("\\", "/")
            candidates = [
                os.path.join(data_dir, img),
                os.path.join(base, img),
                img,
            ]
            img_path = None
            for c in candidates:
                if os.path.isfile(c):
                    img_path = c
                    break
            if img_path is None:
                continue
            items.append((img_path, str(label)))
    else:
        is_csv = labels_file.endswith(".csv")
        with open(labels_file, "r", encoding="utf-8") as f:
            if is_csv:
                reader = csv.reader(f)
                header = next(reader, None)
                if header is not None and not (len(header) >= 2 and ("image" in header[0].lower() or header[0].lower().endswith("id"))):
                    img = header[0].strip().replace("\\", "/")
                    label = header[1].strip()
                    items.append((img, label))
                for row in reader:
                    if len(row) < 2:
                        continue
                    img = row[0].strip().replace("\\", "/")
                    label = row[1].strip()
                    items.append((img, label))
            else:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    parts = s.replace("\t", " ").split()
                    if len(parts) < 2:
                        continue
                    img = parts[0].strip().replace("\\", "/")
                    label = parts[1].strip()
                    items.append((img, label))
        base = os.path.dirname(data_dir.rstrip("/"))
        root = os.path.dirname(base)
        resolved = []
        for img, label in items:
            if os.path.isabs(img):
                img_path = img
            else:
                candidates = [
                    os.path.join(data_dir, img),
                    os.path.join(base, img),
                    os.path.join(root, img),
                    img,
                ]
                img_path = None
                for c in candidates:
                    if os.path.isfile(c):
                        img_path = c
                        break
            if img_path is not None and os.path.isfile(img_path):
                resolved.append((img_path, label))
        items = resolved
    labels = sorted(set(l for _, l in items))
    for l in labels:
        mapping[l] = []
    for p, l in items:
        mapping[l].append(p)
    classes = labels
    return classes, mapping

def split_fewshot(mapping, k, val_per_class, test_per_class, seed):
    rng = random.Random(seed)
    train, val, test = [], [], []
    for c, files in mapping.items():
        fs = files[:]
        rng.shuffle(fs)
        tk = fs[:k]
        rv = fs[k:k+val_per_class]
        rt = fs[k+val_per_class:k+val_per_class+test_per_class]
        for p in tk:
            train.append((p, c))
        for p in rv:
            val.append((p, c))
        for p in rt:
            test.append((p, c))
    return train, val, test

def build_ds(items, class_to_idx, img_size, batch, shuffle, aug, preprocess=None):
    paths = [p for p, _ in items]
    labels = [class_to_idx[c] for _, c in items]
    ds = tf.data.Dataset.from_tensor_slices((tf.constant(paths, dtype=tf.string), tf.constant(labels, dtype=tf.int32)))
    def _load(p, y):
        x = tf.io.read_file(p)
        x = tf.image.decode_image(x, channels=3, expand_animations=False)
        x = tf.image.convert_image_dtype(x, tf.float32)
        if aug:
            x = tf.image.resize(x, [img_size+32, img_size+32])
            x = tf.image.random_flip_left_right(x)
            x = tf.image.random_crop(x, [img_size, img_size, 3])
            x = tf.image.random_brightness(x, 0.1)
            x = tf.image.random_contrast(x, 0.8, 1.2)
            x = tf.image.random_saturation(x, 0.8, 1.2)
        else:
            x = tf.image.resize(x, [img_size, img_size])
        if preprocess is not None:
            x = preprocess(x)
        return x, y
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(4096)
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds

def build_model(num_classes, img_size, base, training_flag=False):
    if base == "efficientnet_b0":
        backbone = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(img_size, img_size, 3))
    elif base == "mobilenet_v2":
        backbone = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(img_size, img_size, 3))
    else:
        backbone = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(img_size, img_size, 3))
    x = tf.keras.layers.Input(shape=(img_size, img_size, 3))
    y = backbone(x, training=training_flag)
    y = tf.keras.layers.GlobalAveragePooling2D()(y)
    y = tf.keras.layers.Dropout(0.2)(y)
    y = tf.keras.layers.Dense(num_classes, kernel_regularizer=tf.keras.regularizers.l2(1e-5))(y)
    model = tf.keras.Model(x, y)
    return model, backbone

def unfreeze_top_layers(backbone, n):
    if n <= 0:
        return
    total = len(backbone.layers)
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= total - n

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=False)
    parser.add_argument("--classes", type=int, default=61)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--val-per-class", type=int, default=5)
    parser.add_argument("--test-per-class", type=int, default=5)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--base", default="efficientnet_b0")
    parser.add_argument("--max-params", type=int, default=20000000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--labels-file", default=None)
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--unfreeze-top", type=int, default=20)
    args = parser.parse_args()

    model, backbone = build_model(args.classes, args.img_size, args.base, training_flag=False)
    total_params = model.count_params()
    print(total_params)
    if total_params > args.max_params:
        raise ValueError("parameter limit exceeded")
    if args.dry_run or not args.data_dir:
        return

    classes, mapping = list_images(args.data_dir)
    if len(classes) == 0:
        lf = args.labels_file or find_labels_file(args.data_dir)
        if lf is None:
            raise ValueError("no class subdirectories found and no labels file detected; provide --labels-file")
        classes, mapping = list_images_with_labels(args.data_dir, lf)
    if len(classes) != args.classes:
        print(len(classes))
    class_to_idx = {c: i for i, c in enumerate(sorted(classes))}
    train_items, val_items, test_items = split_fewshot(mapping, args.k, args.val_per_class, args.test_per_class, args.seed)
    if len(train_items) == 0:
        raise ValueError("no training items after sampling; check dataset and parameters")
    if args.base == "efficientnet_b0":
        preprocess = tf.keras.applications.efficientnet.preprocess_input
    elif args.base == "mobilenet_v2":
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    else:
        preprocess = None
    train_ds = build_ds(train_items, class_to_idx, args.img_size, args.batch, True, True, preprocess)
    val_ds = build_ds(val_items, class_to_idx, args.img_size, args.batch, False, False, preprocess)
    test_ds = build_ds(test_items, class_to_idx, args.img_size, args.batch, False, False, preprocess)

    backbone.trainable = False
    opt1 = tf.keras.optimizers.Adam(learning_rate=1e-3)
    loss1 = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=opt1, loss=loss1, metrics=["accuracy"])
    ckpt = tf.keras.callbacks.ModelCheckpoint("crop_fewshot_best.h5", monitor="val_accuracy", save_best_only=True, save_weights_only=True)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True)
    rlrop = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5)
    model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs, callbacks=[ckpt, es, rlrop])

    unfreeze_top_layers(backbone, args.unfreeze_top)
    for layer in backbone.layers:
        if hasattr(layer, "_name") and ("bn" in layer.name or "batch_normalization" in layer.name):
            layer.trainable = True
    model2, backbone2 = build_model(args.classes, args.img_size, args.base, training_flag=True)
    backbone2.set_weights(backbone.get_weights())
    model2.layers[-1].set_weights(model.layers[-1].get_weights())
    opt2 = tf.keras.optimizers.Adam(learning_rate=1e-4)
    loss2 = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model2.compile(optimizer=opt2, loss=loss2, metrics=["accuracy"])
    model2.fit(train_ds, validation_data=val_ds, epochs=max(args.epochs - args.head_epochs, 1), callbacks=[ckpt, es, rlrop])
    _, acc = model2.evaluate(test_ds)
    print(acc)
    model2.save("crop_fewshot_model")

if __name__ == "__main__":
    main()