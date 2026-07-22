# 工厂烟火监控服务

## 安装

```sh
git clone --recurse-submodules <仓库地址> /opt/smoke-monitor
cd /opt/smoke-monitor
git submodule update --init --recursive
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

## 本地测试

```sh
python smoke_monitor.py --test-local VOC2020_test --output local_test_output
```
