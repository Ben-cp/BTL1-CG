# BTL1 - Computer Graphics Project

Dự án này bao gồm hai ứng dụng đồ họa 3D tương tác được xây dựng bằng Python, thư viện `glfw`, và `PyOpenGL` (Modern OpenGL). 

## 1. Mô tả kiến trúc và các thành phần chính

Kiến trúc của dự án được chia thành 3 phần chính, trong đó hai ứng dụng chia sẻ một bộ thư viện đồ họa cốt lõi (`libs`).

### Thư viện cốt lõi (`libs/`)
- **`shader.py` & `buffer.py`**: Quản lý việc biên dịch GLSL Shaders và thao tác với các đối tượng bộ đệm của GPU (VAO, VBO, Uniforms).
- **`transform.py`**: Cung cấp các phép toán ma trận 3D (Tịnh tiến, Xoay, Tỉ lệ, Perspective, LookAt) dựa trên `numpy`.
- **`camera.py`**: Xử lý logic của Camera, bao gồm Trackball Camera (xoay quanh vật thể) và Free Camera (góc nhìn tự do).
- **`lighting.py`**: Quản lý các cấu trúc dữ liệu cho vật liệu và mô hình ánh sáng Phong.

### Ứng dụng 1: Unified 3D Scene Editor (`1.1/`)
- Là một trình biên tập không gian 3D tương tác sử dụng kiến trúc **Scene Graph**.
- Quản lý danh sách các đối tượng hiển thị bao gồm 2D shapes, 3D primitives (cầu, nón, lưới), và các mô hình tải từ file `.obj`/`.ply`.
- Sử dụng giao diện người dùng (GUI) viết bằng `Tkinter` chạy song song với vòng lặp đồ họa để điều khiển thuộc tính vật thể theo thời gian thực.
- Hỗ trợ cơ chế chọn đối tượng bằng raycasting (bắn tia từ màn hình vào không gian 3D).

### Ứng dụng 2: SGD Optimizer Visualizer (`1.2/`)
- Trình mô phỏng trực quan hành vi của các thuật toán tối ưu hóa (Gradient Descent) như SGD, Momentum, Adam, v.v., đi tìm cực tiểu của các hàm toán học 3D.
- **Kiến trúc chuyển động (Motion Architecture)**: Phân tách giữa bộ tối ưu hóa (optimizer) và bộ hiển thị (renderer). Trạng thái vị trí được đưa vào hàng đợi và nội suy với vận tốc đều để tạo chuyển động mượt mà.
- **Mô phỏng vật lý**: Áp dụng mô hình bóng lăn không trượt (rolling without slipping) cho các Agent trên bề mặt 3D.
- Hỗ trợ đa góc nhìn bằng `glViewport` và dùng `matplotlib` để sinh các đường đồng mức (contour lines) cho góc nhìn 2D orthographic.

---

## 2. Tính năng đã hiện thực và Hướng dẫn sử dụng

### Ứng dụng 1: 3D Scene Editor
**Các tính năng nổi bật:**
- Tải và kết xuất mô hình 3D phức tạp (OBJ/PLY) sử dụng `trimesh`.
- Tạo mới các hình khối cơ bản (sphere, cube, polygon, v.v.).
- Camera kép: Góc nhìn tự do (như game FPS) và góc nhìn Trackball (như phần mềm CAD).
- Giao diện Tkinter cho phép thêm đối tượng, tinh chỉnh phép biến đổi (Scale, Rotate, Translate) và thay đổi chế độ kết xuất (Wireframe, Solid, ...).

**Hướng dẫn sử dụng:**
1. Mở terminal và chạy lệnh: `python 1.1/viewer.py`
2. Cửa sổ đồ họa 3D và cửa sổ điều khiển Tkinter sẽ xuất hiện.
3. **Điều khiển Camera**:
   - `Tab`: Chuyển đổi giữa Trackball Camera và Free Camera.
   - Chuột trái: Nhấn giữ và kéo để xoay Trackball Camera.
   - Chuột phải: Nhấn giữ và kéo để di chuyển (pan) Trackball Camera.
   - Cuộn chuột: Phóng to / Thu nhỏ (Zoom).
   - `W/A/S/D`, `E/C`: Di chuyển Free Camera (Lên, Xuống, Trái, Phải, Tiến, Lùi).
4. **Sử dụng Scene Editor**: 
   - Dùng cửa sổ Tkinter để nhấn "Load Model" hoặc tạo "Primitives". 
   - Chọn đối tượng trong danh sách để áp dụng thay đổi tọa độ, góc xoay hoặc kích thước.

### Ứng dụng 2: SGD Optimizer Visualizer
**Các tính năng nổi bật:**
- Trực quan hóa 6 thuật toán Gradient Descent: BatchGD, SGD, MiniBatchSGD, Momentum, Nesterov, Adam.
- Quỹ đạo di chuyển (Trajectory) vẽ bám sát bề mặt 3D và bóng của quỹ đạo chiếu xuống mặt phẳng đáy.
- Điều khiển góc nhìn đa dạng: Picture-in-Picture (PiP), Split-Screen, hoặc chỉ hiển thị Contour.
- Tùy chỉnh trực tiếp các tham số siêu việt (Learning rate, Momentum, v.v.) qua GUI.

**Hướng dẫn sử dụng:**
1. Mở terminal và chạy lệnh: `python 1.2/main.py`
2. Một cửa sổ 3D và một bảng điều khiển Tkinter sẽ hiện lên.
3. **Mô phỏng**:
   - Nhấn chuột trái lên lưới (grid) trong môi trường 3D để chọn điểm xuất phát.
   - Bên bảng Tkinter, cấu hình tham số cho thuật toán, chọn hàm số muốn tối ưu và nhấn **Start** để mô phỏng.
   - Sử dụng thanh trượt "Sim Speed" để điều chỉnh tốc độ lăn của các viên bi.
4. **Góc nhìn**:
   - Nhấn phím `M` để chuyển đổi các chế độ xem: Picture-in-Picture (mặc định), Split-Screen (Chia đôi màn hình), và Contour Only (Chỉ xem bản đồ đồng mức 2D).

---

## 3. Hướng dẫn cài đặt

### Yêu cầu hệ thống
- Python 3.8 hoặc mới hơn.
- Hệ điều hành: Windows, macOS hoặc Linux.

### Cài đặt thư viện phụ thuộc
Dự án sử dụng các thư viện ngoài để xử lý toán học, tải mô hình và kết xuất đồ họa. Mở terminal tại thư mục gốc `BTL1` và thực hiện cài đặt thông qua `pip`:

```bash
pip install -r requirements.txt
```

*(Các thư viện chính bao gồm: `numpy`, `glfw`, `PyOpenGL`, `trimesh`, `Pillow`, `matplotlib`, `opencv-python`, `pandas`)*. Lưu ý: Thư viện `tkinter` thường được tích hợp sẵn trong bộ cài đặt Python chuẩn.

### Khởi chạy dự án
Vì dự án được chia làm hai ứng dụng độc lập, bạn sẽ cần khởi chạy riêng lẻ tùy vào mục đích:

- **Chạy ứng dụng Scene Editor**:
  ```bash
  cd BTL1
  python 1.1/viewer.py
  ```

- **Chạy ứng dụng SGD Visualizer**:
  ```bash
  cd BTL1
  python 1.2/main.py
  ```
