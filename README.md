深度学习目标检测中yolov5单目相机测速测距，，pyqt
@[toc]

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/effd644e187d4d7f8e0eff1d279bb041.png)
yolov5单目相机测速测距，测速测距，pyqt
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/de74a525dd8d4daaab817d1e848efbf3.png)
基于YOLOv5的单目相机测速、测距，并结合PyQt进行可视化展示，是一个复杂的项目。它涉及到多个步骤和技术点，包括目标检测、深度估计、运动分析以及GUI开发。大致的框架和学习代码示例，帮助你开始这个项目。仅供参考学习使用。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/068e48ab6fa84cafb0467bfcf2fd073d.png)

### 一、环境准备

#### 1. 安装必要的库
确保安装了以下Python库：
```bash
pip install torch torchvision opencv-python PyQt5 numpy scipy
```

#### 2. 下载YOLOv5模型
从YOLOv5官方仓库下载预训练模型：
```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
```

### 二、目标检测与深度估计

#### 1. 使用YOLOv5进行目标检测
```python
import torch
from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.torch_utils import select_device, time_synchronized

def detect_objects(weights='yolov5s.pt', imgsz=640, source='data/images'):
    device = select_device('')
    half = device.type != 'cpu'  # half precision only supported on CUDA

    model = attempt_load(weights, map_location=device)  # load FP32 model
    stride = int(model.stride.max())  # model stride
    imgsz = check_img_size(imgsz, s=stride)  # check img_size

    if half:
        model.half()  # to FP16

    dataset = LoadImages(source, img_size=imgsz, stride=stride)

    names = model.module.names if hasattr(model, 'module') else model.names
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]

    for path, img, im0s, vid_cap in dataset:
        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()  # uint8 to fp16/32
        img /= 255.0  # 0 - 255 to 0.0 - 1.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        pred = model(img, augment=False)[0]
        pred = non_max_suppression(pred, 0.25, 0.45, classes=None, agnostic=False)

        for i, det in enumerate(pred):  # detections per image
            p, s, im0, frame = path, '', im0s, getattr(dataset, 'frame', 0)

            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
            if len(det):
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                for *xyxy, conf, cls in reversed(det):
                    label = f'{names[int(cls)]} {conf:.2f}'
                    plot_one_box(xyxy, im0, label=label, color=colors[int(cls)], line_thickness=3)

    return im0
```

#### 2. 单目相机深度估计
使用预训练的深度估计模型（如MiDaS）进行深度估计：
```python
import cv2
import torch
import numpy as np
from midas.dpt_depth import DPTDepthModel
from midas.midas_net import MidasNet
from midas.transforms import Resize, NormalizeImage, PrepareForNet

def estimate_depth(image_path):
    model_type = "dpt_large"  # MiDaS v3 - Large     (highest accuracy, slowest inference speed)
    midas = DPTDepthModel(
        path="models/dpt_large-midas-2f21e586.pt",
        backbone="vitl16_384",
        non_negative=True,
    )
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    midas.to(device)
    midas.eval()

    transform = Resize(
        384, 384,
        resize_target=None,
        keep_aspect_ratio=True,
        ensure_multiple_of=32,
        resize_method="upper_bound",
        image_interpolation_method=cv2.INTER_CUBIC,
    )

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0

    image_transformed = transform({"image": image})["image"]
    image_transformed = torch.from_numpy(image_transformed).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        prediction = midas(image_transformed)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

    return prediction
```

### 三、运动分析与轨迹追踪

#### 1. 轨迹追踪
使用卡尔曼滤波器进行目标跟踪：
```python
import numpy as np
import cv2

class KalmanFilter:
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)

    def predict(self, coordX, coordY):
        measured = np.array([[np.float32(coordX)], [np.float32(coordY)]])
        self.kf.correct(measured)
        predicted = self.kf.predict()
        x, y = int(predicted[0]), int(predicted[1])
        return x, y
```

### 四、PyQt GUI开发

#### 1. 创建基本的PyQt界面
```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget
from PyQt5.QtGui import QPixmap

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("YOLOv5 Single Camera Detection System")

        layout = QVBoxLayout()

        self.label = QLabel(self)
        layout.addWidget(self.label)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def update_image(self, image_path):
        pixmap = QPixmap(image_path)
        self.label.setPixmap(pixmap)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 五、整合与测试

将上述各个部分整合起来，形成一个完整的系统。你可以根据实际需求调整代码逻辑和参数设置。构建出一个功能完善的YOLOv5单目测距检测系统。

代码示例，仅供参考学习使用。
