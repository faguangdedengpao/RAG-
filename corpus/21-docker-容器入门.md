# Docker 容器技术入门

## Docker 是什么

Docker 是应用容器化平台：把应用连同它的运行环境（依赖、配置、代码）打包成一个镜像，在任何装有 Docker 的机器上以容器方式运行。容器与虚拟机（VM）的区别：虚拟机虚拟化整个操作系统，容器共享宿主操作系统内核，只隔离进程和文件系统。因此容器更轻量：启动秒级、占用内存小、资源密度高。Docker 的核心概念：镜像（Image）是只读模板；容器（Container）是镜像的运行实例；仓库（Registry）存放镜像。

## 常用命令

Docker 日常命令：docker pull 镜像名 拉取镜像；docker images 查看本地镜像；docker run 参数 镜像名 运行容器；docker ps 查看运行中的容器；docker ps -a 查看全部容器；docker stop 容器 停止；docker rm 容器 删除；docker rmi 镜像 删除镜像。常用参数：-d 后台运行、-p 端口映射、-v 数据卷挂载、--name 命名、-e 环境变量。docker exec -it 容器 bash 进入容器调试。docker logs 容器 查看日志。

## 镜像与 Dockerfile

镜像通过 Dockerfile 构建。一个简单示例：FROM python:3.11 指定基础镜像；WORKDIR /app 设置工作目录；COPY . . 复制代码；RUN pip install -r requirements.txt 安装依赖；CMD [python, app.py] 启动命令。构建命令 docker build -t 镜像名 .。优化技巧：把依赖安装放在代码复制之前，利用层缓存加速重复构建；合并 RUN 命令减少层数；多阶段构建减小镜像体积。镜像分层：每行指令生成一层，层可缓存复用。

## 数据卷与持久化

容器是临时的：删除容器后内部数据消失。持久化方案：数据卷（Volume）和数据挂载（Bind Mount）。数据卷由 Docker 管理：docker run -v 卷名:/data；挂载把宿主机目录映射进容器：-v /宿主机路径:/容器路径。容器里的数据库（如向量库）必须挂载数据卷，否则容器重建数据丢失。挂载还能实现「容器运行、宿主机备份」：直接备份宿主机目录即可。多容器共享数据也用同一挂载。

## Docker Compose

多容器应用用 Docker Compose 编排。docker-compose.yml 定义服务、网络、卷。示例：一个服务跑向量库，一个服务跑应用。常用命令：docker-compose up -d 启动全部服务；docker-compose down 停止并删除；docker-compose logs 查看日志；docker-compose ps 查看状态。Compose 文件用 YAML 编写，关键字段：services（服务列表）、image（镜像）、ports（端口映射）、volumes（卷）、environment（环境变量）、depends_on（依赖顺序）。

## 国内镜像加速

Docker 官方仓库（Docker Hub）在国内访问不稳定，配置镜像加速器：在 Docker 配置里设置 registry-mirrors，使用国内镜像源地址。拉取特定镜像失败时，尝试换镜像源或换 tag。私有仓库自建用 registry 镜像。注意镜像安全：只拉取官方或可信来源的镜像，运行前审查 Dockerfile 和入口命令，避免供应链投毒。容器内的 Python 环境同样使用清华 PyPI 等国内源加速依赖安装。