# Python 数据处理实用技巧

## 文件读写

Python 处理文档的第一步是正确读写文件。读取文本用 open 函数加 encoding 参数：open(path, encoding=utf-8)。写文件统一用 UTF-8：open(path, w, encoding=utf-8)，配合 newline 参数控制换行。Windows 上尤其要注意编码，用 pathlib 的 Path 对象更现代：Path(path).read_text(encoding=utf-8)、Path(path).write_text(content, encoding=utf-8)。二进制文件（PDF、图片）用 rb/wb 模式。读写大量小文件时，逐个打开关闭会有开销，可以批量处理。

## 字符串处理

文本清洗离不开字符串操作。常用方法：strip 去首尾空白、split 按分隔符切分、join 拼接、replace 替换、startswith/endswith 判断前后缀。正则表达式 re 模块更强大：re.sub 替换、re.split 切分、re.findall 提取。中文文本处理中，正则常用于：去掉 URL、合并断行、规范化空白、切分句子。注意正则的贪婪与非贪婪：.* 贪婪匹配到最后一个，.*? 非贪婪匹配到第一个。

## 列表与字典

列表和字典是数据处理的主力数据结构。列表推导式 [x for x in items if cond] 简洁高效；字典推导式 {k:v for ...} 快速构建映射。统计出现次数用 collections.Counter；默认字典 defaultdict 避免 KeyError；有序字典 OrderedDict 保持插入顺序。对文件处理而言，常用模式：遍历目录文件列表、按来源字段聚合统计、去重（set 或 dict）。数据结构选对，代码量能少一半。

## 异常处理

Python 用 try/except 处理异常。捕获异常要具体：except FileNotFoundError、except UnicodeDecodeError，而不是裸 except。需要清理资源时用 finally 或 with 语句（with 自动关闭文件）。批量处理单个文件失败不应中断整体：把每个文件包在 try/except 里，记录失败原因继续下一个。异常信息要保留上下文：except Exception as e: logger.error(f处理 {path} 失败: e)。好的异常处理让批处理脚本在遇到脏数据时不会整个崩溃。

## 进度反馈

处理大量文件时给用户进度反馈。命令行场景打印进度：print(f正在处理 {i}/{total}: {name})，配合 end=\r 实现原地刷新。也可以写一个简单的进度函数，每处理一个文件回调一次。GUI 场景用进度条控件。进度反馈的意义不仅是体验，更是排查问题：卡在哪个文件一目了然。批量导入脚本的进度设计：文件级进度（第几个文件）加块级进度（当前文件写入多少块）。

## 数据持久化

处理结果需要持久化。轻量场景用 JSON：json.dump 写入、json.load 读取，中文要 ensure_ascii=False。状态记录（如文件哈希）用 JSON 文件最方便。结构化表格数据用 CSV：csv 模块读写。复杂查询场景用 SQLite：sqlite3 标准库。知识库系统的状态文件（文件哈希、块数）就是典型的 JSON 持久化。选择持久化方案的原则：数据量小、结构简单用 JSON；需要查询和关系用 SQLite；需要向量检索用专用向量库。