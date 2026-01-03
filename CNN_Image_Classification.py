import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image, ImageOps
import os
import tkinter as tk
from tkinter import filedialog
import numpy as np

# ------------------------
# 1. MNIST transform for training
# ------------------------
mnist_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# ------------------------
# 2. Load MNIST dataset
# ------------------------
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=mnist_transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# ------------------------
# 3. Define CNN
# ------------------------
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(64*12*12, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ------------------------
# 4. Setup device
# ------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)

# ------------------------
# 5. Training function
# ------------------------
def train_model(model, train_loader, device, epochs=5):
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(1, epochs+1):
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            if batch_idx % 100 == 0:
                print(f"Train Epoch: {epoch} [{batch_idx*len(data)}/{len(train_loader.dataset)}]  Loss: {loss.item():.6f}")

# ------------------------
# 6. Load or train model
# ------------------------
model_path = "mnist_cnn.pth"
if not os.path.exists(model_path):
    print("Training CNN...")
    train_model(model, train_loader, device, epochs=5)
    torch.save(model.state_dict(), model_path)
    print("Model saved as mnist_cnn.pth")
else:
    print("Loading pre-trained model...")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

# ------------------------
# 7. Preprocess and center digit
# ------------------------
def preprocess_image(image_path):
    """
    Open an image, center the digit, resize to 28x28, invert if needed, normalize.
    Works for most handwritten digit images.
    """
    img = Image.open(image_path).convert('L')  # grayscale

    # Automatic inversion if background is white
    img_np = np.array(img)
    if np.mean(img_np) > 127:
        img = ImageOps.invert(img)
        img_np = np.array(img)

    # Crop the digit (fix x/y coordinates)
    y_coords, x_coords = np.where(img_np > 10)
    if len(x_coords) > 0 and len(y_coords) > 0:
        x0, x1 = x_coords.min(), x_coords.max()
        y0, y1 = y_coords.min(), y_coords.max()
        img = img.crop((x0, y0, x1, y1))
    else:
        # If no digit detected, use full image
        img = img

    # Resize to 20x20 and paste on 28x28 canvas
    img = img.resize((20, 20), Image.Resampling.LANCZOS)
    new_img = Image.new('L', (28,28), 0)  # black background
    new_img.paste(img, ((28-20)//2, (28-20)//2))

    # Convert to tensor and normalize like MNIST
    img_tensor = transforms.ToTensor()(new_img)
    img_tensor = transforms.Normalize((0.1307,), (0.3081,))(img_tensor)
    return img_tensor.unsqueeze(0).to(device)  # add batch dimension

# ------------------------
# 8. Predict digit
# ------------------------
def predict_image(model, device, image_path):
    img_tensor = preprocess_image(image_path)
    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        pred = output.argmax(dim=1, keepdim=True)
    print(f"The predicted digit is: {pred.item()}")

# ------------------------
# 9. Interactive file selection
# ------------------------
def select_image_and_predict():
    root = tk.Tk()
    root.withdraw()  # hide main window
    file_path = filedialog.askopenfilename(
        title="Select a handwritten digit image",
        filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")]
    )
    if file_path:
        predict_image(model, device, file_path)
    else:
        print("No file selected.")

# ------------------------
# 10. Run program
# ------------------------
if __name__ == "__main__":
    select_image_and_predict()