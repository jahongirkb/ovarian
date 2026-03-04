import streamlit as st
import numpy as np
import cv2
import torch
import torch.nn as nn

# ---------------------------
# 1) U-Net (same as training)
# ---------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        self.inc   = DoubleConv(in_ch, base)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base, base*2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base*2, base*4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base*4, base*8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base*8, base*16))

        self.up1   = nn.ConvTranspose2d(base*16, base*8, 2, stride=2)
        self.conv1 = DoubleConv(base*16, base*8)

        self.up2   = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.conv2 = DoubleConv(base*8, base*4)

        self.up3   = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.conv3 = DoubleConv(base*4, base*2)

        self.up4   = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.conv4 = DoubleConv(base*2, base)

        self.outc  = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5); x = torch.cat([x, x4], dim=1); x = self.conv1(x)
        x = self.up2(x ); x = torch.cat([x, x3], dim=1); x = self.conv2(x)
        x = self.up3(x ); x = torch.cat([x, x2], dim=1); x = self.conv3(x)
        x = self.up4(x ); x = torch.cat([x, x1], dim=1); x = self.conv4(x)
        return self.outc(x)

# ---------------------------
# 2) Load model (cached)
# ---------------------------
@st.cache_resource
def load_model(weights_path: str, device: str):
    model = UNet(in_ch=1, out_ch=1, base=32).to(device)
    state = torch.load(weights_path, map_location=device)
    # agar siz torch.save(model.state_dict()) qilgan bo‘lsangiz:
    model.load_state_dict(state)
    model.eval()
    return model

def preprocess(image_bgr: np.ndarray, img_size: int):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    x = gray.astype(np.float32) / 255.0
    x = torch.from_numpy(x).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    return gray, x

def overlay_mask(gray: np.ndarray, mask01: np.ndarray):
    # gray: (H,W) uint8
    g3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay = g3.copy()
    overlay[mask01 == 1] = (0, 0, 255)  # red overlay
    blended = cv2.addWeighted(g3, 0.7, overlay, 0.3, 0)
    return blended

# ---------------------------
# 3) Streamlit UI
# ---------------------------
st.set_page_config(page_title="Ovarian US Segmentation", layout="wide")
st.title("Ovarian Ultrasound Tumor Segmentation (U-Net)")

weights_path = st.sidebar.text_input("Model weights path", "best_unet_otu2d.pt")
img_size = st.sidebar.selectbox("Input size", [256, 320, 384], index=0)
thr = st.sidebar.slider("Mask threshold", 0.1, 0.9, 0.5, 0.05)

device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.write("Device:", device)

uploaded = st.file_uploader("Upload ultrasound image (jpg/png)", type=["jpg", "jpeg", "png"])

if uploaded:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img_bgr is None:
        st.error("Image could not be read.")
        st.stop()

    model = load_model(weights_path, device)

    gray, x = preprocess(img_bgr, img_size)
    x = x.to(device)

    with torch.no_grad():
        logits = model(x)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()  # (H,W)
        mask = (prob > thr).astype(np.uint8)

    blended = overlay_mask(gray, mask)

    c1, c2, c3 = st.columns(3)
    c1.image(gray, caption="Qayta ishlangan kiruvchi tasvir", clamp=True)
    c2.image((prob * 255).astype(np.uint8), caption="Model bashorati", clamp=True)
    c3.image(blended[:, :, ::-1], caption="Tasvirdagi mask")  # BGR->RGB
else:
    st.info("Rasm yuklang — model mask chiqaradi.")