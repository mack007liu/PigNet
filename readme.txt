目标不：
拍一张猪群的照片，系统自动识别猪只及体温，同时结合热成像判断体温异常。
   
猪场情况：
1.是多猪混养。
2.猪只有佩戴耳标，体重等可识别标记（但容易被咬破，模糊）。 
3.猪场规模：上万只。以育肥猪为主。
4.现有资源：没有数据，需要先找开源的相似数据；采集设备：打算购买设备安装固定位置采集，远程传送。
5.精度与验收标准：可以参考的行业标准或对标产品。



请帮我搭建一个"猪群检测+热成像体温异常识别"的多模态视觉项目工程脚手架,要求如下:

【项目结构】
创建以下目录结构:
- data/
  - raw/rgb/          # 原始可见光图像
  - raw/thermal/       # 原始热成像图像
  - annotations/       # 标注文件(COCO格式)
  - calibration/       # 双光谱标定参数
- src/
  - detection/         # 猪只检测模块(基于YOLOv8,用ultralytics库)
  - tracking/          # 多目标跟踪模块(ByteTrack)
  - reid/              # 个体Re-ID特征提取模块
  - thermal_fusion/    # RGB-热成像配准与测温提取模块
  - anomaly/           # 体温异常判定模块(规则引擎+可扩展统计模型)
  - pipeline/          # 端到端推理pipeline,串联以上模块
- configs/             # yaml配置文件(模型路径、阈值参数等)
- scripts/
  - download_open_datasets.py   # 下载并整理Roboflow/HuggingFace开源猪检测数据集
  - calibrate_cameras.py        # RGB-热成像双目标定脚本(基于棋盘格)
  - train_detection.py          # 检测模型训练入口
  - run_inference.py            # 单张图像/视频流端到端推理入口
- tests/                # 单元测试

【技术要求】
1. detection模块:用ultralytics YOLOv8实现,支持从预训练权重微调,输出格式为COCO风格的bbox+置信度
2. thermal_fusion模块:实现基于单应性矩阵(Homography)的RGB-热成像坐标映射函数,输入RGB检测框,输出对应热成像区域的温度统计值(均值/最大值/指定关键点温度,如猪耳根、眼周区域)
3. anomaly模块:实现一个可配置阈值的异常判定函数,输入体表温度+环境温度,输出是否疑似异常(先用简单的经验公式做占位,预留后续替换为回归校正模型的接口)
4. pipeline模块:实现一个完整的推理流程类PigMonitorPipeline,方法包括:
   - detect_pigs(rgb_frame) -> 检测结果列表
   - track_pigs(detections) -> 带track_id的跟踪结果
   - extract_temperature(track_results, thermal_frame, homography_matrix) -> 每头猪的温度读数
   - check_anomaly(temperature_readings) -> 异常猪只列表
   - run(rgb_frame, thermal_frame) -> 完整结果(检测框+跟踪ID+温度+异常标记)
5. 所有模块要有清晰的接口注释和类型标注(type hints),方便后续替换具体算法实现
6. 用pytest写基础的单元测试,验证pipeline在mock数据下能跑通(不依赖真实模型权重)
7. requirements.txt包含: ultralytics, opencv-python, numpy, pyyaml, pytest

先创建目录结构和空模块骨架,再逐步实现每个模块的核心函数,每完成一个模块跑一次对应的单元测试确认可运行。