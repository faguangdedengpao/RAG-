# Linux 常用命令速查

## 文件操作

Linux 一切皆文件。文件操作命令：ls 列目录、cd 切换目录、pwd 显示当前路径、mkdir 建目录、touch 建空文件、cp 复制、mv 移动/重命名、rm 删除、cat 查看文件、less 分页查看、head/tail 看头部/尾部、grep 搜索内容、find 查找文件。示例：ls -la 显示全部文件含隐藏；tail -f 日志实时跟踪；grep -r 关键词 目录 递归搜索；find / -name 文件名 全盘查找。危险命令注意：rm -rf 不可恢复，使用前确认路径。

## 权限与用户

Linux 权限模型：文件属主、属组、其他用户三类，读（r=4）、写（w=2）、执行（x=1）三种权限。查看权限 ls -l；修改权限 chmod 数字（如 chmod 755）；修改属主 chown 用户:组 文件。用户管理：useradd 加用户、passwd 设密码、usermod 改属性、userdel 删用户。sudo 以管理员执行。提权最小化原则：日常用普通用户，需要时 sudo。权限问题是 Linux 新手最常踩的坑：脚本没有执行权限（chmod +x 解决）、文件不可写。

## 进程与系统

系统状态查看：top 实时进程监控（CPU、内存）、ps 进程列表（ps aux 全量）、free 内存使用、df 磁盘空间、du 目录占用、uptime 负载。进程管理：kill 进程号 结束进程、kill -9 强制结束、pgrep 按名查进程、nohup 命令 & 后台运行。系统服务：systemctl start/stop/status/restart 服务名。排查卡顿：先 top 看 CPU 和内存，再看磁盘 df，最后看日志。OOM（内存耗尽）是常见故障：dmesg 查看内核日志、合理配置 swap。

## 网络命令

网络诊断命令：ping 测连通性、curl 访问接口（curl -v 详细输出）、wget 下载、ss/netstat 查看端口监听、ssh 远程登录、scp 传输文件、nslookup/dig 解析域名。端口排查：ss -tlnp 查看监听端口和进程；端口被占用用 fuser -k 端口号 释放。curl 是排查 HTTP 服务的利器：curl http://localhost:11434/v1/models 测 Ollama 服务。下载限速或失败：wget -c 断点续传。防火墙：ufw 或 iptables 管理规则，放行需要的端口。

## 文本处理三剑客

grep、sed、awk 是文本处理的三剑客。grep 搜索：grep 关键词 文件、grep -E 扩展正则、grep -c 计数。sed 流编辑：sed s/旧/新/g 替换、sed -n 5,10p 打印指定行、sed -i 原地修改。awk 文本分析：awk {print } 取第一列、awk -F: 指定分隔符、awk NR%2==0 偶数行。日志分析、配置修改、数据提取都靠它们。示例：grep ERROR app.log | awk {print , } | sort | uniq -c 统计错误的时间分布。

## 环境与自动化

环境变量：export 临时设置、echo  查看、PATH 决定命令搜索路径。配置文件：~/.bashrc 每次登录加载、~/.profile 登录时加载。自动化：cron 定时任务（crontab -e 编辑，分时日月周格式）、shell 脚本（#!/bin/bash 开头、chmod +x、./脚本 执行）。脚本调试：bash -x 脚本 跟踪执行。常见工具：screen/tmux 会话保持、rsync 同步、tar 打包压缩。Linux 的学习路径：先熟练掌握文件、权限、进程、网络四类命令，再学脚本自动化，最后深入系统原理。