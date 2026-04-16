import os
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from src.fft import compute_fft

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor()
])

class DeepfakeDataset(Dataset):
    def __init__(self, root_dir, seq_len=4):
        self.samples = []
        self.seq_len = seq_len

        for label in ["real", "fake"]:
            label_path = os.path.join(root_dir, label)

            for video_folder in os.listdir(label_path):
                video_path = os.path.join(label_path, video_folder)
                frames = sorted(os.listdir(video_path))

                if len(frames) >= seq_len:
                    self.samples.append((video_path, 0 if label == "real" else 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        frames = sorted(os.listdir(video_path))[:self.seq_len]

        images, ffts = [], []

        for frame in frames:
            img_path = os.path.join(video_path, frame)
            image = cv2.imread(img_path)

            fft_img = compute_fft(image)

            image = transform(image)

            fft_img = fft_img.astype("uint8")
            fft_img = cv2.merge([fft_img, fft_img, fft_img])
            fft_img = transform(fft_img)

            images.append(image)
            ffts.append(fft_img)

        return torch.stack(images), torch.stack(ffts), torch.tensor(label, dtype=torch.float32)