# Git 版本控制基础

## Git 是什么

Git 是目前最流行的分布式版本控制系统，由 Linus Torvalds 开发。它记录文件的每次修改历史，支持多人协作、分支管理、回滚到任意版本。与集中式版本控制（SVN）不同，Git 每个开发者本地都有完整仓库，离线也能提交和查看历史。核心概念：仓库（Repository）保存全部历史和当前状态；提交（Commit）是某时刻所有文件的快照；分支（Branch）是独立的开发线；远程（Remote）是与他人共享的仓库副本。

## 基本命令流

日常使用的 Git 命令流：git init 初始化仓库；git add 文件 暂存修改；git commit -m 提交说明 生成快照；git status 查看状态；git log 查看历史；git diff 查看差异。撤销操作：git checkout -- 文件 丢弃未暂存的修改；git reset HEAD 文件 取消暂存；git revert 提交 创建反向提交回滚历史。提交信息要写清楚「做了什么、为什么」，方便日后追溯。

## 分支与合并

分支让开发互不干扰。git branch 分支名 创建分支；git checkout 分支名 切换；git merge 分支名 合并。合并冲突（Conflict）发生在两个分支修改了同一处代码，需要手动解决：编辑冲突标记的文件，保留正确内容后提交。分支策略常见两种：主干开发（所有人在 master 上小步提交）和功能分支（每个功能一个分支，完成后合并）。个人项目用主干开发足够，多人协作建议功能分支加 Pull Request 审查。

## 与远程仓库协作

远程仓库让协作成为可能。git clone 地址 克隆仓库；git push 推送到远程；git pull 拉取远程更新；git fetch 只获取不合并。配置远程：git remote add origin 地址。国内访问 GitHub 慢或不通时，可以配置代理或镜像：git config --global http.proxy 或使用 ghproxy 类加速服务。认证方式：HTTPS 用 token，SSH 用密钥对。git remote -v 查看远程地址，git config -l 查看配置。

## 忽略文件与安全

.gitignore 文件列出不需要跟踪的内容：临时文件、编译产物、密钥、虚拟环境目录。常见忽略项：__pycache__、.venv、*.log、.env。密钥和密码绝不能提交进仓库，即使后来删除也会留在历史里。检查敏感信息是否入库：git log -p 文件名。发现误提交敏感信息要立即轮换该密钥，而不只是删除文件。本地知识库项目里，数据库文件（.db）和模型目录也应加入 .gitignore。

## 本地仓库的日常使用

个人项目使用 Git 的推荐习惯：项目初始化就 git init 并写好 .gitignore；每完成一个功能点提交一次；提交信息用动词开头描述改动；重要节点打标签 git tag；定期 git gc 清理冗余。版本控制的价值在回滚：改坏了随时 git checkout 回到上一个可用状态。即使不推送到远程，本地版本历史也是对项目的完整备份。