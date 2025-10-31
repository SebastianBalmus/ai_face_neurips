import os
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import torchvision
from PIL import Image
from tqdm import tqdm

model_path = "model_path"
num_classes = 2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = models.maxvit_t(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model.load_state_dict(torch.load(f"{model_path}/best_mobilenet_v2_model.pth"))
model = model.to(device)
model.eval()

BATCH_SIZE = 512
IMG_SIZE = 224

class CustomDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = self.dataframe.iloc[idx]['Image Path']
        image = Image.open(img_path).convert('RGB')
        label = self.dataframe.iloc[idx]['Target']

        if self.transform:
            image = self.transform(image)

        return image, label

class RGB2YUV:
    def __call__(self, img):
        # img is a PIL Image
        return img.convert('YCbCr')
    
transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((224, 224)),
    RGB2YUV(),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=[0.502, 0.390, 0.344],std=[0.267, 0.233, 0.227]),
])

test_folder = "/media/Datasets/AI_Face_imagesV2/ai_face_competition_testset/"
test_images = [f for f in os.listdir(test_folder) if f.endswith('.png')]
test_images.sort()

df = pd.DataFrame(test_images, columns=['Image Path'])
df['Image Path'] = test_folder + df['Image Path']
df['Target'] = 0  # dummy target column

test_data = CustomDataset(df, transform=transform)

test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

all_test_preds = [] 

if num_classes == 2:
    with torch.no_grad():
        for images, _ in tqdm(test_loader):
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_test_preds.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())
    
    all_preds = pd.Series(all_test_preds, name='Predicted')
elif num_classes == 1:
    with torch.no_grad():
        for inputs, _ in tqdm(test_loader):
            inputs = inputs.to(device)
            
            outputs = model(inputs)
            
            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).long()
            
            all_test_preds.extend(probs.cpu().numpy())

    all_preds = pd.Series([pred[0] for pred in all_test_preds], name='Predicted')

output_dir = f"./submission_outputs/{model_path}/"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

with open(os.path.join(output_dir, 'submitted_scores.txt'), 'w') as f:
    for idx, row in df.iterrows():
        f.write(f"{row['Image Path'].replace('/media/Datasets/AI_Face_imagesV2', '')}\t{all_preds.iloc[idx]:.5f}\n")
print("Test predictions saved to", os.path.join(output_dir, 'submitted_scores.txt'))