#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimized few-shot training script (single-file replacement)
Improvements made:
- mixed precision (autocast + GradScaler)
- optional in-memory image caching (raw PIL objects) to avoid repeated disk IO
- optional precompute backbone features for head-only training to speed up "head_epochs"
- better DataLoader defaults (num_workers/persistent_workers/pin_memory)
- cuDNN benchmark on when appropriate
- fix missing --save-dir arg
- reduced overhead in train loop and safer cutmix/mixup implementation
- useful CLI flags to control speed vs. augmentation
"""

import os
import random
import argparse
import csv
import math
import time
from PIL import Image
import torch
import torchvision
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights, mobilenet_v2, MobileNet_V2_Weights
from tqdm.auto import tqdm


def list_images(data_dir):
    classes = []
    mapping = {}
    for name in sorted(os.listdir(data_dir)):
        p = os.path.join(data_dir, name)
        if os.path.isdir(p):
            classes.append(name)
    for c in classes:
        cls_dir = os.path.join(data_dir, c)
        files = []
        for root, _, fns in os.walk(cls_dir):
            for fn in fns:
                lf = fn.lower()
                if lf.endswith('.jpg') or lf.endswith('.jpeg') or lf.endswith('.png') or lf.endswith('.bmp'):
                    files.append(os.path.join(root, fn))
        files.sort()
        mapping[c] = files
    return classes, mapping


def find_labels_file(data_dir):
    base = os.path.dirname(data_dir.rstrip('/'))
    candidates = [
        os.path.join(base, 'labels.csv'),
        os.path.join(base, 'train_labels.csv'),
        os.path.join(base, 'train.txt'),
        os.path.join(base, 'train_list.txt'),
        os.path.join(base, 'train_list.json'),
        os.path.join(base, 'labels.txt'),
        os.path.join(base, 'AgriculturalDisease_train_annotations.csv'),
        os.path.join(base, 'AgriculturalDisease_train_annotations.json'),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def list_images_with_labels(data_dir, labels_file):
    items = []
    if labels_file.endswith('.json'):
        import json
        with open(labels_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        def gf(obj, keys):
            for k in keys:
                v = obj.get(k) if isinstance(obj, dict) else None
                if v is not None:
                    return v
            return None
        iterable = data if isinstance(data, list) else data.get('annotations', [])
        for obj in iterable:
            img = gf(obj, ['image','image_id','img','path','file_name'])
            label = gf(obj, ['label','class','disease_class','category','cls'])
            if img is None or label is None:
                continue
            img = str(img).strip().replace('\\','/')
            label = str(label).strip()
            items.append((img, label))
    else:
        is_csv = labels_file.endswith('.csv')
        with open(labels_file, 'r', encoding='utf-8') as f:
            if is_csv:
                reader = csv.reader(f)
                first = next(reader, None)
                if first is not None and len(first) >= 2 and ('image' in first[0].lower() or first[0].lower().endswith('id')):
                    # header - skip
                    pass
                else:
                    if first:
                        items.append((first[0].strip().replace('\\','/'), first[1].strip()))
                for row in reader:
                    if len(row) < 2:
                        continue
                    items.append((row[0].strip().replace('\\','/'), row[1].strip()))
            else:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    parts = s.replace('\t',' ').split()
                    if len(parts) < 2:
                        continue
                    items.append((parts[0].strip().replace('\\','/'), parts[1].strip()))
    base = os.path.dirname(data_dir.rstrip('/'))
    root = os.path.dirname(base)
    resolved = []
    for img, label in items:
        if os.path.isabs(img):
            img_path = img
        else:
            cands = [
                os.path.join(data_dir, img),
                os.path.join(base, img),
                os.path.join(root, img),
                img,
            ]
            img_path = None
            for c in cands:
                if os.path.isfile(c):
                    img_path = c
                    break
        if img_path is not None and os.path.isfile(img_path):
            resolved.append((img_path, label))
    labels = sorted(set(l for _, l in resolved))
    mapping = {l: [] for l in labels}
    for p, l in resolved:
        mapping[l].append(p)
    classes = labels
    return classes, mapping


def split_fewshot(mapping, k, val_per_class, test_per_class, seed, val_rest=False):
    rng = random.Random(seed)
    train, val, test = [], [], []
    for c, files in mapping.items():
        fs = files[:]
        rng.shuffle(fs)
        tk = fs[:k]
        tt = fs[k:k+test_per_class]
        rem = fs[k+test_per_class:]
        rv = rem if val_rest else rem[:val_per_class]
        for p in tk:
            train.append((p, c))
        for p in rv:
            val.append((p, c))
        for p in tt:
            test.append((p, c))
    return train, val, test


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, items, class_to_idx, img_size, aug, strong=False, cache_images=False, preload_once=False):
        self.items = items
        self.class_to_idx = class_to_idx
        self.cache_images = cache_images  # keep raw PIL in memory to avoid disk IO
        self.preload_once = preload_once  # if True, apply transforms once and store - saves CPU but reduces augmentation
        mean = [0.485,0.456,0.406]
        std = [0.229,0.224,0.225]
        self.aug = aug
        if aug:
            if strong:
                self.tf = transforms.Compose([
                    transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                    transforms.RandomRotation(15),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                    transforms.RandomErasing(p=0.25),
                ])
            else:
                self.tf = transforms.Compose([
                    transforms.Resize(img_size+32),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomCrop(img_size),
                    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(img_size),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        self._cache = None
        if self.cache_images:
            # pre-load raw PIL images into memory (but do not apply tf unless preload_once)
            self._cache = [None] * len(self.items)
            for i, (p, _) in enumerate(self.items):
                try:
                    im = Image.open(p).convert('RGB')
                except Exception:
                    im = None
                self._cache[i] = im

        if self.preload_once and self.cache_images:
            # apply tf once and store tensors (saves CPU at cost of removing stochastic augmentation)
            for i, im in enumerate(self._cache):
                if im is None:
                    continue
                self._cache[i] = self.tf(im)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p, c = self.items[idx]
        if self.cache_images:
            im = self._cache[idx]
            if im is None:
                # fallback to disk
                im = Image.open(p).convert('RGB')
            if self.preload_once:
                x = im
            else:
                # im may be PIL.Image or raw tensor (if something went wrong)
                if isinstance(im, Image.Image):
                    x = self.tf(im)
                else:
                    # if cache contained a tensor already
                    x = im
        else:
            img = Image.open(p).convert('RGB')
            x = self.tf(img)
        y = self.class_to_idx[c]
        return x, y


def build_model(num_classes, base):
    if base == 'efficientnet_b0':
        m = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        in_f = m.classifier[1].in_features
        m.classifier[1] = torch.nn.Linear(in_f, num_classes)
    elif base == 'mobilenet_v2':
        m = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        in_f = m.classifier[1].in_features
        m.classifier[1] = torch.nn.Linear(in_f, num_classes)
    else:
        m = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        in_f = m.classifier[1].in_features
        m.classifier[1] = torch.nn.Linear(in_f, num_classes)
    return m


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def rand_bbox(W, H, lam):
    cut_rat = float(math.sqrt(max(0.0, 1.0 - lam)))
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = random.randint(0, W - 1)
    cy = random.randint(0, H - 1)
    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, W)
    y2 = min(cy + cut_h // 2, H)
    return x1, y1, x2, y2


# training loops using mixed precision

def train_epoch(model, loader, device, criterion, optimizer, scaler, progress=True, mixup_alpha=0.0, cutmix_alpha=0.0):
    model.train()
    total = 0
    correct = 0
    loss_sum = 0.0
    iterator = tqdm(loader, leave=False, desc='train') if progress else loader
    for x, y in iterator:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad()
        use_cutmix = cutmix_alpha > 0.0
        use_mixup = (not use_cutmix) and mixup_alpha > 0.0
        with torch.cuda.amp.autocast(enabled=(device.type=='cuda')):
            if use_cutmix or use_mixup:
                idx = torch.randperm(x.size(0)).to(device)
                y2 = y[idx]
                if use_cutmix:
                    lam = float(torch.distributions.Beta(cutmix_alpha, cutmix_alpha).sample())
                    B, C, H, W = x.size()
                    x1, y1, x2, y2c = rand_bbox(W, H, lam)
                    x[:, :, y1:y2c, x1:x2] = x[idx, :, y1:y2c, x1:x2]
                    lam_eff = 1 - ((x2 - x1) * (y2c - y1)) / (W * H)
                    out = model(x)
                    loss = lam_eff * criterion(out, y) + (1 - lam_eff) * criterion(out, y2)
                else:
                    lam = float(torch.distributions.Beta(mixup_alpha, mixup_alpha).sample())
                    x = lam * x + (1 - lam) * x[idx]
                    out = model(x)
                    loss = lam * criterion(out, y) + (1 - lam) * criterion(out, y2)
            else:
                out = model(x)
                loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += float(loss.item()) * x.size(0)
        pred = out.argmax(1)
        correct += int((pred == y).sum().item())
        total += x.size(0)
    return loss_sum/total if total>0 else 0.0, correct/total if total>0 else 0.0


def eval_epoch(model, loader, device, criterion, progress=True):
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    iterator = tqdm(loader, leave=False, desc='val') if progress else loader
    with torch.no_grad():
        for x, y in iterator:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=(device.type=='cuda')):
                out = model(x)
                loss = criterion(out, y)
            loss_sum += float(loss.item()) * x.size(0)
            pred = out.argmax(1)
            correct += int((pred == y).sum().item())
            total += x.size(0)
    return loss_sum/total if total>0 else 0.0, correct/total if total>0 else 0.0


def unfreeze_top(model, base, n):
    if n <= 0:
        return
    # works for both mobilenet and efficientnet features
    children = list(model.features.children())
    for i, layer in enumerate(children):
        req = i >= len(children) - n
        for p in layer.parameters():
            p.requires_grad = req


def precompute_backbone_features(model, dataset, device, batch_size=64, workers=4):
    """Run model (up to penultimate pooling layer) over dataset and return TensorDataset of features+labels.
    This speeds up "head-only" training drastically because classifier becomes small.
    Implementation relies on model.features -> flatten -> classifier[0] (for effnet/mobilenet) structure.
    """
    model.eval()
    dd = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=torch.cuda.is_available())
    feats = []
    labels = []
    with torch.no_grad():
        for x, y in tqdm(dd, desc='precompute'):
            x = x.to(device)
            # get backbone features by forwarding and extracting features before final classifier
            # for efficientnet and mobilenet_v2, forward to get embedding via model.features + adaptive pool
            out = model.features(x)
            # out shape (B, C, H, W) -> adaptive pooling
            out = torch.nn.functional.adaptive_avg_pool2d(out, 1).reshape(x.size(0), -1)
            feats.append(out.cpu())
            labels.append(y)
    feats = torch.cat(feats, dim=0)
    labels = torch.cat(labels, dim=0)
    td = torch.utils.data.TensorDataset(feats, labels)
    return td


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--classes', type=int, default=61)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--val-per-class', type=int, default=5)
    parser.add_argument('--test-per-class', type=int, default=0)
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--base', default='efficientnet_b0')
    parser.add_argument('--max-params', type=int, default=20000000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--labels-file', default=None)
    parser.add_argument('--val-rest', action='store_true')
    parser.add_argument('--only-sample', action='store_true')
    parser.add_argument('--head-epochs', type=int, default=10)
    parser.add_argument('--unfreeze-top', type=int, default=20)
    parser.add_argument('--val-every', type=int, default=5)
    parser.add_argument('--limit-train', type=int, default=0)
    parser.add_argument('--workers', type=int, default=min(8, (os.cpu_count() or 4)))
    parser.add_argument('--no-progress', action='store_true')
    parser.add_argument('--require-gpu', action='store_true')
    parser.add_argument('--val-batch', type=int, default=None)
    parser.add_argument('--persistent-workers', action='store_true')
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--aug-strong', action='store_true')
    parser.add_argument('--mixup-alpha', type=float, default=0.0)
    parser.add_argument('--cutmix-alpha', type=float, default=0.0)
    parser.add_argument('--save-dir', default='./checkpoints')
    parser.add_argument('--save-best', default=None, help='path to save best checkpoint (overrides save-dir/best.pt)')
    parser.add_argument('--save-final', default=None, help='path to save final checkpoint (overrides save-dir/final.pt)')
    parser.add_argument('--load-model', default=None, help='checkpoint path to resume from (expects keys: model_state, optimizer_state, epoch)')
    parser.add_argument('--resume-optimizer', action='store_true', help='also resume optimizer state from checkpoint')
    parser.add_argument('--resume-phase', default='auto', choices=['auto','head','fine'], help='resume phase: auto detects by epoch in checkpoint')
    parser.add_argument('--cache-images', action='store_true', help='cache raw images into RAM to reduce disk IO')
    parser.add_argument('--preload-once', action='store_true', help='apply transforms once and cache tensors (reduces augmentation variability)')
    parser.add_argument('--head-precompute', action='store_true', help='precompute backbone features for head epochs')
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    classes, mapping = list_images(args.data_dir)
    if len(classes) == 0:
        lf = args.labels_file or find_labels_file(args.data_dir)
        if lf is None:
            raise ValueError('no class subdirectories found and no labels file detected; provide --labels-file')
        classes, mapping = list_images_with_labels(args.data_dir, lf)
    if len(classes) != args.classes:
        print(f'warning: found {len(classes)} classes (expected {args.classes})')
    class_to_idx = {c: i for i, c in enumerate(sorted(classes))}
    train_items, val_items, test_items = split_fewshot(mapping, args.k, args.val_per_class, args.test_per_class, args.seed, val_rest=args.val_rest)
    print('train_count=', len(train_items))
    print('val_count=', len(val_items))
    if args.only_sample:
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.require_gpu and device.type != 'cuda':
        raise RuntimeError('CUDA GPU not available. Install CUDA/cuDNN and matching PyTorch build, or remove --require-gpu.')

    # performance knobs
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    model = build_model(args.classes, args.base)
    total_params = count_params(model)
    print('total params:', total_params)
    if total_params > args.max_params:
        raise ValueError('parameter limit exceeded')
    model.to(device)

    # freeze backbone for head training phase
    for p in model.features.parameters():
        p.requires_grad = False

    os.makedirs(args.save_dir, exist_ok=True)
    best_path = args.save_best or os.path.join(args.save_dir, 'best.pt')
    final_path = args.save_final or os.path.join(args.save_dir, 'final.pt')

    # datasets with optional caching
    train_ds = ImageDataset(train_items, class_to_idx, args.img_size, aug=True, strong=args.aug_strong, cache_images=args.cache_images, preload_once=args.preload_once)
    val_ds = ImageDataset(val_items, class_to_idx, args.img_size, aug=False, cache_images=args.cache_images, preload_once=True)

    vb = args.val_batch if args.val_batch is not None else args.batch
    # DataLoader defaults tuned for speed
    dl_kwargs = dict(batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=torch.cuda.is_available(), persistent_workers=args.persistent_workers, prefetch_factor=args.prefetch_factor)
    vdl_kwargs = dict(batch_size=vb, shuffle=False, num_workers=args.workers, pin_memory=torch.cuda.is_available(), persistent_workers=args.persistent_workers, prefetch_factor=args.prefetch_factor)
    train_loader = torch.utils.data.DataLoader(train_ds, **dl_kwargs)
    val_loader = torch.utils.data.DataLoader(val_ds, **vdl_kwargs)

    # optimizer / loss
    opt1 = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type=='cuda'))

    best_val = -1.0
    best_epoch = 0
    start_head = 0
    start_fine = 0

    if args.load_model is not None and os.path.isfile(args.load_model):
        ckpt = torch.load(args.load_model, map_location=device)
        if 'model_state' in ckpt:
            model.load_state_dict(ckpt['model_state'])
            print(f"loaded model state from {args.load_model}")
        ep = int(ckpt.get('epoch', 0))
        phase = args.resume_phase
        if phase == 'auto':
            phase = 'fine' if ep > args.head_epochs else 'head'
        if phase == 'head':
            start_head = min(ep, args.head_epochs)
            if args.resume_optimizer and 'optimizer_state' in ckpt:
                try:
                    opt1.load_state_dict(ckpt['optimizer_state'])
                    print("resumed head optimizer state")
                except Exception as e:
                    print(f"warn: failed to resume head optimizer: {e}")
        else:
            start_fine = max(0, ep - args.head_epochs)
        # carry over best validation if present
        if 'val_acc' in ckpt:
            best_val = float(ckpt['val_acc'])
            best_epoch = ep

    # optionally precompute features for head-only training
    if args.head_precompute:
        print('Precomputing backbone features for head epochs (faster head training)')
        feat_td = precompute_backbone_features(model, train_ds, device, batch_size=min(256, args.batch*4), workers=max(0, args.workers))
        feat_vtd = precompute_backbone_features(model, val_ds, device, batch_size=min(256, vb*4), workers=max(0, args.workers))
        train_loader_head = torch.utils.data.DataLoader(feat_td, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=torch.cuda.is_available())
        val_loader_head = torch.utils.data.DataLoader(feat_vtd, batch_size=vb, shuffle=False, num_workers=args.workers, pin_memory=torch.cuda.is_available())

        # temporarily replace classifier to accept feature vectors
        # find classifier linear and keep as-is (it expects same size)
        # we will train with same optimizer but only classifier params were unfrozen
        head_loader_train = train_loader_head
        head_loader_val = val_loader_head

        for epoch in range(args.head_epochs):
            tl, ta = train_epoch(model, head_loader_train, device, criterion, opt1, scaler, progress=not args.no_progress, mixup_alpha=0.0, cutmix_alpha=0.0)
            if (epoch + 1) % args.val_every == 0:
                vl, va = eval_epoch(model, head_loader_val, device, criterion, progress=not args.no_progress)
            else:
                vl, va = 0.0, 0.0
            print(f'HeadEpoch {epoch+1}/{args.head_epochs} - loss: {tl:.4f} - acc: {ta:.4f} - val_loss: {vl:.4f} - val_acc: {va:.4f}')
            if va > best_val:
                best_val = va
                best_epoch = epoch + 1
                torch.save({'epoch': best_epoch, 'model_state': model.state_dict(), 'optimizer_state': opt1.state_dict(), 'val_acc': va, 'val_loss': vl}, os.path.join(args.save_dir, 'best.pt'))
    else:
        # normal head training (classifier only)
        for epoch in range(start_head, args.head_epochs):
            tl, ta = train_epoch(model, train_loader, device, criterion, opt1, scaler, progress=not args.no_progress, mixup_alpha=args.mixup_alpha, cutmix_alpha=args.cutmix_alpha)
            if (epoch + 1) % args.val_every == 0:
                vl, va = eval_epoch(model, val_loader, device, criterion, progress=not args.no_progress)
            else:
                vl, va = 0.0, 0.0
            print(f'HeadEpoch {epoch+1}/{args.head_epochs} - loss: {tl:.4f} - acc: {ta:.4f} - val_loss: {vl:.4f} - val_acc: {va:.4f}')
            if va > best_val:
                best_val = va
                best_epoch = epoch + 1
                torch.save({'epoch': best_epoch, 'model_state': model.state_dict(), 'optimizer_state': opt1.state_dict(), 'val_acc': va, 'val_loss': vl}, best_path)

    # unfreeze top layers and continue fine-tuning
    unfreeze_top(model, args.base, args.unfreeze_top)
    opt2 = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    # resume optimizer for fine phase if requested
    if args.load_model is not None and args.resume_optimizer:
        try:
            ckpt = torch.load(args.load_model, map_location=device)
            if 'optimizer_state' in ckpt and (args.resume_phase == 'fine' or (args.resume_phase=='auto' and int(ckpt.get('epoch',0))>args.head_epochs)):
                opt2.load_state_dict(ckpt['optimizer_state'])
                print("resumed fine optimizer state")
        except Exception as e:
            print(f"warn: failed to resume fine optimizer: {e}")

    total_epochs = max(args.epochs - args.head_epochs, 1)
    for epoch in range(start_fine, total_epochs):
        tl, ta = train_epoch(model, train_loader, device, criterion, opt2, scaler, progress=not args.no_progress, mixup_alpha=args.mixup_alpha, cutmix_alpha=args.cutmix_alpha)
        if (epoch + 1) % args.val_every == 0:
            vl, va = eval_epoch(model, val_loader, device, criterion, progress=not args.no_progress)
        else:
            vl, va = 0.0, 0.0
        print(f'FineEpoch {epoch+1}/{total_epochs} - loss: {tl:.4f} - acc: {ta:.4f} - val_loss: {vl:.4f} - val_acc: {va:.4f}')
        if va > best_val:
            best_val = va
            best_epoch = args.head_epochs + (epoch + 1)
            torch.save({'epoch': best_epoch, 'model_state': model.state_dict(), 'optimizer_state': opt2.state_dict(), 'val_acc': va, 'val_loss': vl}, best_path)

    tl, ta = eval_epoch(model, val_loader, device, criterion, progress=not args.no_progress)
    print('final val acc:', ta)
    torch.save({'epoch': args.head_epochs + total_epochs, 'model_state': model.state_dict(), 'optimizer_state': opt2.state_dict(), 'val_acc': ta, 'val_loss': tl}, final_path)


if __name__ == '__main__':
    main()
