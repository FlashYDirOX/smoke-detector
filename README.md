# Factory smoke/fire monitor

This service discovers authorized Hikvision RTSP cameras on `192.168.10.0/24`,
keeps a small `cameras.csv` registry, captures one frame per camera every five
seconds, and uses the bundled YOLOv5 model to detect `fire` and `smoke`.

## Configure

Edit these values at the top of `smoke_monitor.py` before running:

```python
RTSP_USERNAME = "your-camera-username"
RTSP_PASSWORD = "your-camera-password"
WECOM_WEBHOOK = "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=YOUR-BOT-KEY"
```

Install dependencies in the deployment Python/Conda environment:

```sh
python -m pip install -r requirements.txt
```

## Run

Create or refresh the camera list without RTSP credentials (records hosts with
port 554 open):

```sh
python smoke_monitor.py --discover --discover-only --network 192.168.10.0/24
```

Run the monitor continuously. It scans the network at startup, refreshes the
camera list every hour, and checks each registered camera every five seconds:

```sh
python smoke_monitor.py --discover --discovery-every 3600 \
  --camera-list cameras.csv --interval 5
```

When smoke or fire is detected, the program logs a warning and posts `疑似火灾/烟雾`
plus an annotated camera image to the configured WeCom group bot. Alerts are
limited to one per camera per 60 seconds; change this with `--cooldown`.

Test the local VOC sample data:

```sh
python smoke_monitor.py --test-local VOC2020_test --output local_test_output
```

## Linux cron supervision

Cron does not itself keep a process alive, so use `flock` to ensure at most one
monitor runs and let cron restart it within one minute if it exits. Replace the
two absolute paths below with the deployment directory and Conda interpreter.

```sh
mkdir -p /opt/smoke-monitor/logs
crontab -e
```

Add these lines to the user's crontab:

```cron
@reboot /usr/bin/flock -n /tmp/smoke-monitor.lock /opt/conda/envs/operant/bin/python /opt/smoke-monitor/smoke_monitor.py --discover --discovery-every 3600 --camera-list /opt/smoke-monitor/cameras.csv --interval 5 >> /opt/smoke-monitor/logs/monitor.log 2>&1
* * * * * /usr/bin/flock -n /tmp/smoke-monitor.lock /opt/conda/envs/operant/bin/python /opt/smoke-monitor/smoke_monitor.py --discover --discovery-every 3600 --camera-list /opt/smoke-monitor/cameras.csv --interval 5 >> /opt/smoke-monitor/logs/monitor.log 2>&1
```

The cron job starts the monitor after boot and restarts it after a failure. For
production service management, `systemd` is generally preferable to cron.

## Model source

`fire-smoke-detect-yolov4` is a Git submodule pointing to the upstream
[gengyanlei/fire-smoke-detect-yolov4](https://github.com/gengyanlei/fire-smoke-detect-yolov4)
repository. This local checkout includes a PyTorch checkpoint-loading
compatibility commit; push that submodule commit to an accessible fork before
sharing this parent repository. Clone a shared copy with:

```sh
git clone --recurse-submodules <this-repository-url>
```
