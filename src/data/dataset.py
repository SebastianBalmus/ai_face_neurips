import pandas as pd
from PIL import Image as pil_image
from torch.utils.data import Dataset
import torchvision.transforms as T


transform = T.Compose(
    [
        T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        ),
    ]
)


class TestDatasetEffort(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        image_col: str = "Image Path",
    ):
        self.df = df
        self.image_col = image_col
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = row[self.image_col]
        image = pil_image.open(img_path).convert("RGB")
        image = self.transform(image)

        return image
