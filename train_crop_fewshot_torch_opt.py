import os
import random
import argparse
import csv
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
        base = os.path.dirname(data_dir.rstrip('/'))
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
                if first is not None:
                    if len(first) >= 2 and ('image' in first[0].lower() or first[0].lower().endswith('id')):
                        pass
                    else:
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
    def __init__(self, items, class_to_idx, img_size, aug, strong=False):
        self.items = items
        self.class_to_idx = class_to_idx
        mean = [0.485,0.456,0.406]
        std = [0.229,0.224,0.225]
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
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        p, c = self.items[idx]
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
    cut_rat = float(torch.sqrt(torch.tensor(1.0 - lam)))
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = int(torch.randint(0, W, (1,)).item())
    cy = int(torch.randint(0, H, (1,)).item())
    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, W)
    y2 = min(cy + cut_h // 2, H)
    return x1, y1, x2, y2

def unfreeze_top(model, base, n):
    if n <= 0:
        return
    children = list(model.features.children())
    for i, layer in enumerate(children):
        req = i >= len(children) - n
        for p in layer.parameters():
            p.requires_grad = req

def train_epoch(model, loader, device, criterion, optimizer, progress=True, mixup_alpha=0.0, cutmix_alpha=0.0, grad_accum=1, amp=False, scaler=None):
    model.train()
    total = 0
    correct = 0
    loss_sum = 0.0
    iterator = tqdm(loader, leave=False, desc='train') if progress else loader
    accum_count = 0
    optimizer.zero_grad()
    for x, y in iterator:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        use_cutmix = cutmix_alpha > 0.0
        use_mixup = (not use_cutmix) and mixup_alpha > 0.0
        if amp and scaler is not None:
            with torch.cuda.amp.autocast():
                if use_cutmix or use_mixup:
                    idx = torch.randperm(x.size(0)).to(device)
                    y2 = y[idx]
                    if use_cutmix:
                        lam = torch.distributions.Beta(cutmix_alpha, cutmix_alpha).sample().item()
                        B, C, H, W = x.size()
                        x1, y1, x2, y2c = rand_bbox(W, H, lam)
                        x[:, :, y1:y2c, x1:x2] = x[idx, :, y1:y2c, x1:x2]
                        lam_eff = 1 - ((x2 - x1) * (y2c - y1)) / (W * H)
                        out = model(x)
                        loss = lam_eff * criterion(out, y) + (1 - lam_eff) * criterion(out, y2)
                    else:
                        lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().item()
                        x = lam * x + (1 - lam) * x[idx]
                        out = model(x)
                        loss = lam * criterion(out, y) + (1 - lam) * criterion(out, y2)
                else:
                    out = model(x)
                    loss = criterion(out, y)
        else:
            if use_cutmix or use_mixup:
                idx = torch.randperm(x.size(0)).to(device)
                y2 = y[idx]
                if use_cutmix:
                    lam = torch.distributions.Beta(cutmix_alpha, cutmix_alpha).sample().item()
                    B, C, H, W = x.size()
                    x1, y1, x2, y2c = rand_bbox(W, H, lam)
                    x[:, :, y1:y2c, x1:x2] = x[idx, :, y1:y2c, x1:x2]
                    lam_eff = 1 - ((x2 - x1) * (y2c - y1)) / (W * H)
                    out = model(x)
                    loss = lam_eff * criterion(out, y) + (1 - lam_eff) * criterion(out, y2)
                else:
                    lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().item()
                    x = lam * x + (1 - lam) * x[idx]
                    out = model(x)
                    loss = lam * criterion(out, y) + (1 - lam) * criterion(out, y2)
            else:
                out = model(x)
                loss = criterion(out, y)
        if amp and scaler is not None:
            scaler.scale(loss / grad_accum).backward()
        else:
            (loss / grad_accum).backward()
        accum_count += 1
        if accum_count % grad_accum == 0:
            if amp and scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
        loss_sum += float(loss.item()) * x.size(0)
        pred = out.argmax(1)
        correct += int((pred == y).sum().item())
        total += x.size(0)
    return loss_sum/total, correct/total

def eval_epoch(model, loader, device, criterion, progress=True, amp=False):
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    iterator = tqdm(loader, leave=False, desc='val') if progress else loader
    with torch.no_grad():
        for x, y in iterator:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if amp:
                with torch.cuda.amp.autocast():
                    out = model(x)
                    loss = criterion(out, y)
            else:
                out = model(x)
                loss = criterion(out, y)
            loss_sum += float(loss.item()) * x.size(0)
            pred = out.argmax(1)
            correct += int((pred == y).sum().item())
            total += x.size(0)
    return loss_sum/total, correct/total

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=False)
    parser.add_argument('--classes', type=int, default=61)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--val-per-class', type=int, default=5)
    parser.add_argument('--test-per-class', type=int, default=0)
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--batch', type=int, default=32)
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
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--no-progress', action='store_true')
    parser.add_argument('--require-gpu', action='store_true')
    parser.add_argument('--val-batch', type=int, default=None)
    parser.add_argument('--persistent-workers', action='store_true')
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--aug-strong', action='store_true')
    parser.add_argument('--mixup-alpha', type=float, default=0.0)
    parser.add_argument('--cutmix-alpha', type=float, default=0.0)
    parser.add_argument('--save-dir', type=str, default='checkpoints')
    parser.add_argument('--save-best', type=str, default=None)
    parser.add_argument('--save-final', type=str, default=None)
    parser.add_argument('--load-model', type=str, default=None)
    parser.add_argument('--resume-optimizer', action='store_true')
    parser.add_argument('--resume-phase', default='auto', choices=['auto','head','fine'])
    parser.add_argument('--grad-accum', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lr2', type=float, default=1e-4)
    parser.add_argument('--label-smoothing', type=float, default=0.1)
    parser.add_argument('--amp', action='store_true')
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
        print(len(classes))
    class_to_idx = {c: i for i, c in enumerate(sorted(classes))}
    train_items, val_items, test_items = split_fewshot(mapping, args.k, args.val_per_class, args.test_per_class, args.seed, val_rest=args.val_rest)
    print('train_count=', len(train_items))
    print('val_count=', len(val_items))
    if args.only_sample:
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(args.classes, args.base)
    total_params = count_params(model)
    print(total_params)
    if total_params > args.max_params:
        raise ValueError('parameter limit exceeded')
    if args.amp and device.type == 'cuda':
        scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None
    if device.type == 'cuda':
        model.to(device)
        model.to(memory_format=torch.channels_last)
    else:
        model.to(device)

    for p in model.features.parameters():
        p.requires_grad = False
    opt1 = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_path = args.save_best or os.path.join(args.save_dir, 'best.pt')
    final_path = args.save_final or os.path.join(args.save_dir, 'final.pt')
    start_head = 0
    start_fine = 0
    best_val = -1.0
    best_epoch = 0
    # resume
    if args.load_model and os.path.isfile(args.load_model):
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
                except Exception as e:
                    print(f"warn: resume head optimizer failed: {e}")
        else:
            start_fine = max(0, ep - args.head_epochs)
        if 'val_acc' in ckpt:
            best_val = float(ckpt['val_acc'])
            best_epoch = ep

    if args.limit_train:
        train_items = train_items[:args.limit_train]
    train_ds = ImageDataset(train_items, class_to_idx, args.img_size, aug=True, strong=args.aug_strong)
    val_ds = ImageDataset(val_items, class_to_idx, args.img_size, aug=False)
    vb = args.val_batch if args.val_batch is not None else args.batch
    if args.workers > 0:
        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=args.batch,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=args.persistent_workers,
            prefetch_factor=args.prefetch_factor,
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds,
            batch_size=vb,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=args.persistent_workers,
            prefetch_factor=args.prefetch_factor,
        )
    else:
        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=args.batch,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds,
            batch_size=vb,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

    os.makedirs(args.save_dir, exist_ok=True)
    for epoch in range(start_head, args.head_epochs):
        tl, ta = train_epoch(model, train_loader, device, criterion, opt1, progress=(not args.no_progress), mixup_alpha=args.mixup_alpha, cutmix_alpha=args.cutmix_alpha, grad_accum=args.grad_accum, amp=(args.amp and device.type=='cuda'), scaler=scaler)
        if (epoch + 1) % args.val_every == 0:
            vl, va = eval_epoch(model, val_loader, device, criterion, progress=(not args.no_progress), amp=(args.amp and device.type=='cuda'))
            print(f'Epoch {epoch+1}/{args.head_epochs} - loss: {tl:.4f} - acc: {ta:.4f} - val_loss: {vl:.4f} - val_acc: {va:.4f}')
            if va > best_val:
                best_val = va
                best_epoch = epoch + 1
                torch.save({'epoch': best_epoch,'model_state': model.state_dict(),'optimizer_state': opt1.state_dict(),'val_acc': va,'val_loss': vl}, best_path)
        else:
            print(f'Epoch {epoch+1}/{args.head_epochs} - loss: {tl:.4f} - acc: {ta:.4f}')

    unfreeze_top(model, args.base, args.unfreeze_top)
    for p in model.features.parameters():
        if p.requires_grad:
            pass
    opt2 = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr2)
    total_epochs = max(args.epochs - args.head_epochs, 1)
    for epoch in range(start_fine, total_epochs):
        tl, ta = train_epoch(model, train_loader, device, criterion, opt2, progress=(not args.no_progress), mixup_alpha=args.mixup_alpha, cutmix_alpha=args.cutmix_alpha, grad_accum=args.grad_accum, amp=(args.amp and device.type=='cuda'), scaler=scaler)
        if (epoch + 1) % args.val_every == 0:
            vl, va = eval_epoch(model, val_loader, device, criterion, progress=(not args.no_progress), amp=(args.amp and device.type=='cuda'))
            print(f'Epoch {epoch+1}/{total_epochs} - loss: {tl:.4f} - acc: {ta:.4f} - val_loss: {vl:.4f} - val_acc: {va:.4f}')
            if va > best_val:
                best_val = va
                best_epoch = args.head_epochs + (epoch + 1)
                torch.save({'epoch': best_epoch,'model_state': model.state_dict(),'optimizer_state': opt2.state_dict(),'val_acc': va,'val_loss': vl}, best_path)
        else:
            print(f'Epoch {epoch+1}/{total_epochs} - loss: {tl:.4f} - acc: {ta:.4f}')

    vl, va = eval_epoch(model, val_loader, device, criterion, progress=(not args.no_progress), amp=(args.amp and device.type=='cuda'))
    print(va)
    torch.save({'epoch': args.head_epochs + total_epochs,'model_state': model.state_dict(),'optimizer_state': opt2.state_dict(),'val_acc': va,'val_loss': vl}, final_path)

if __name__ == '__main__':
    main()