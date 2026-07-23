# 模型权重

此目录存放本机或服务器上的 YOLOE `.pt` 权重，权重文件不会提交到 Git。

- `models/`：保存候选权重。
- `active.pt`：指向当前默认模型的符号链接，供监控程序和评测脚本使用。
- 其他 `.pt` 文件：保留的候选权重；用 `--weights weights/<文件名>.pt` 临时切换。

将新的已验证权重设为默认值：

```sh
ln -sfn models/<文件名>.pt weights/active.pt
```
