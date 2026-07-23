# 工厂烟火监控服务

## 安装

```sh
git clone <仓库地址> /opt/smoke-monitor
cd /opt/smoke-monitor
python -m pip install -r requirements.txt
```

## systemd 配置

复制服务文件并按实际环境修改 Python 路径和部署目录：

```sh
sudo cp deploy/smoke-monitor.service /etc/systemd/system/smoke-monitor.service
sudo nano /etc/systemd/system/smoke-monitor.service
```

创建运行用户、状态目录和密钥文件：

```sh
sudo useradd --system --no-create-home --shell /usr/sbin/nologin smoke-monitor
sudo install -d -o smoke-monitor -g smoke-monitor -m 700 /var/lib/smoke-monitor
sudo install -d -m 700 /etc/smoke-monitor
sudo nano /etc/smoke-monitor/smoke-monitor.env
```

在 `/etc/smoke-monitor/smoke-monitor.env` 中定义：

```ini
RTSP_USERNAME=你的摄像头用户名
RTSP_PASSWORD=你的摄像头密码
WECOM_WEBHOOK=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=你的机器人密钥
```

限制密钥文件权限并启动服务：

```sh
sudo chown root:smoke-monitor /etc/smoke-monitor/smoke-monitor.env
sudo chmod 640 /etc/smoke-monitor/smoke-monitor.env
sudo systemctl daemon-reload
sudo systemctl enable --now smoke-monitor.service
sudo systemctl status smoke-monitor.service
```

查看日志：

```sh
sudo journalctl -u smoke-monitor.service -f
```

每次检测到火焰或烟雾都会写入：

```text
/var/lib/smoke-monitor/detections.jsonl
```

## 测试模式

测试摄像头监控但不发送 WeCom 或执行外部告警命令：

```sh
python smoke_monitor.py --discover --discovery-every 3600 --camera-list cameras.csv --detection-log detections.jsonl --interval 5 --log-only
```

## 本地测试

```sh
python smoke_monitor.py --test-local <测试文件夹> --output local_test_output
```

## 训练 YOLOE

在 `operant` 环境中训练 YOLOE-26S：

```sh
python train_yoloe.py --device 0
```

没有 NVIDIA GPU 时使用 `--device cpu`。

训练完成后的 `best.pt` 请复制到 `weights/`。默认权重是 `weights/active.pt`；通过
`--weights weights/<模型文件>.pt` 可切换模型。

使用默认 YOLOE 权重进行摄像头检测：

```sh
python smoke_monitor.py --discover --discovery-every 3600 --camera-list cameras.csv --detection-log detections.jsonl --interval 5
```

在 Indoor Fire Smoke 数据集的 `test` 集上评测默认 YOLOE 权重：

```sh
python evaluate_fire_smoke_models.py --dataset "data/Indoor Fire Smoke" --split test --output-dir evaluation_results
```

快速试运行前 20 张图像：

```sh
python evaluate_fire_smoke_models.py --dataset "data/Indoor Fire Smoke" --max-images 20
```

评测结果目录包含：

```text
evaluation_results/
├── results.json
└── yoloe/
```

`results.json` 还会列出每个失败图片的推理耗时、标注框、预测框、误报、漏检和对应 IoU 阈值；
运行时也会逐条输出这些失败案例。

本地测试和摄像头监控都会在日志中输出每张图像的 `inference` 毫秒耗时；阳性检测的
`detections.jsonl` 记录中也包含 `inference_ms`。
