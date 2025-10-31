import torch
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from src.model import EffortDetector
from src.data import TestDataset


data = pd.read_csv("./dataset/testset_annotations.csv")
dataset = TestDataset(data)
loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EffortDetector().to(device)
model.load_from_checkpoint(
    "./src/weights/effort_clip_L14_trainOn_FaceForensic.pth", device=device
)

all_pred_probs = []

for images in tqdm(loader):
    images = images.to(device)
    pred_probs = model(images, predict_logits=True)

    pred_probs = torch.softmax(pred_probs, dim=1)[:, 1].detach().cpu().numpy().tolist()

    all_pred_probs.extend(pred_probs)


data["Target"] = all_pred_probs

with open("submitted_scores.txt", "w") as f:
    for idx, row in data.iterrows():
        f.write(
            f"{row['Image Path'].replace('/media/Datasets/AI_Face_imagesV2', '')}\t{data['Target'].iloc[idx]:.5f}\n"
        )
