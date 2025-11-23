# train.py

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pathlib
import shutil
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch import nn, optim
from torchmetrics import F1Score
import torchvision.models as models
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# -----------------------------
# 1. Load dataset paths
# -----------------------------
ROOT = pathlib.Path("./train_images")
patterns = ["*.jpg","*.JPG","*.jpeg","*.JPEG","*.png","*.PNG"]

all_imgs = []
for pat in patterns:
    all_imgs.extend(ROOT.rglob(pat))

df = pd.DataFrame({"filepath": sorted(all_imgs)})
df["label"] = df["filepath"].apply(lambda p: p.parent.name)
print(df.shape, "images across", df["label"].nunique(), "classes")

# Plot distribution
plt.figure(figsize=(10,4))
sns.countplot(data=df, x="label", order=df["label"].value_counts().index)
plt.xticks(rotation=45, ha="right")
plt.title("Number of images per disease class")
plt.tight_layout()
plt.show()

# Show sample images
samples = (
    df.groupby("label").apply(lambda g: g.sample(1, random_state=42))
    .reset_index(drop=True)
)
n = len(samples)
cols, rows = 5, (n + 4)//5
plt.figure(figsize=(cols*3, rows*3))
for i, row in samples.iterrows():
    img = plt.imread(row.filepath)
    plt.subplot(rows, cols, i+1)
    plt.imshow(img)
    plt.title(row.label)
    plt.axis("off")
plt.tight_layout()
plt.show()

# -----------------------------
# 2. Train / Val / Test Split
# -----------------------------
train_df, temp_df = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=42
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42
)
print("Train:", len(train_df), "Val:", len(val_df), "Test:", len(test_df))

def build_folder(split_df, split_name):
    base = pathlib.Path(f"data/{split_name}")
    for _, r in split_df.iterrows():
        dst = base / r.label
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.filepath, dst)

for df_split, name in [(train_df,"train"), (val_df,"val"), (test_df,"test")]:
    build_folder(df_split, name)

print("Folder structure ready under data/{train,val,test}")

# -----------------------------
# 3. Transforms & Datasets
# -----------------------------
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2,0.2,0.2,0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

train_ds = datasets.ImageFolder("data/train", transform=train_tf)
val_ds   = datasets.ImageFolder("data/val",   transform=val_tf)
test_ds  = datasets.ImageFolder("data/test",  transform=val_tf)

train_dl = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
val_dl   = torch.utils.data.DataLoader(val_ds,   batch_size=32, num_workers=4, pin_memory=True)
test_dl  = torch.utils.data.DataLoader(test_ds,  batch_size=32, num_workers=4, pin_memory=True)

print("Classes:", train_ds.classes)
print("Batches per epoch:", len(train_dl))

# -----------------------------
# 4. Model Setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = len(train_ds.classes)

model = models.mobilenet_v2(weights="IMAGENET1K_V1")
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0 for _ in range(num_classes)], device=device))
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

f1_metric = F1Score(task="multiclass", num_classes=num_classes, average="macro").to(device)

# -----------------------------
# 5. Training Functions
# -----------------------------
def train_epoch():
    model.train()
    running_loss = 0.0
    f1_metric.reset()
    for imgs, labels in train_dl:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        f1_metric.update(logits.softmax(dim=1), labels)
    return running_loss / len(train_dl.dataset), f1_metric.compute().item()

def validate_epoch():
    model.eval()
    running_loss = 0.0
    f1_metric.reset()
    with torch.no_grad():
        for imgs, labels in val_dl:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            running_loss += loss.item() * imgs.size(0)
            f1_metric.update(logits.softmax(dim=1), labels)
    return running_loss / len(val_dl.dataset), f1_metric.compute().item()

# -----------------------------
# 6. Training Loop
# -----------------------------
best_val_f1, patience, trigger = 0.0, 5, 0

for epoch in range(1, 21):
    train_loss, train_f1 = train_epoch()
    val_loss, val_f1     = validate_epoch()
    scheduler.step()

    print(f"Epoch {epoch:02d}  Train loss {train_loss:.3f}  Train F1 {train_f1:.3f}  "
          f"Val loss {val_loss:.3f}  Val F1 {val_f1:.3f}")

    if val_f1 > best_val_f1:
        best_val_f1, trigger = val_f1, 0
        torch.save(model.state_dict(), "best_mobilenetv2.pth")
    else:
        trigger += 1
        if trigger >= patience:
            print("No improvement for 5 epochs, stopping early.")
            break

print("Best Val F1:", best_val_f1)

# -----------------------------
# 7. Load Best Model & Test
# -----------------------------
model = models.mobilenet_v2(pretrained=False)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, num_classes)
model.load_state_dict(torch.load("best_mobilenetv2.pth"))
model = model.to(device)
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for imgs, labels in test_dl:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print("Classification Report on Test Set:")
print(classification_report(all_labels, all_preds, target_names=test_ds.classes))

f1_metric = F1Score(task="multiclass", num_classes=num_classes, average="macro").to(device)
f1_metric.update(torch.tensor(all_preds).to(device), torch.tensor(all_labels).to(device))
print(f"Test F1 Score: {f1_metric.compute().item():.4f}")
