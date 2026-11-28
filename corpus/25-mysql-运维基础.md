# MySQL 运维与优化基础

## MySQL 安装与配置

MySQL 是最流行的开源关系数据库。Windows 安装方式：官方安装包（MySQL Installer）或免安装 zip 解压版。免安装版配置步骤：解压到目录、复制 my.ini 示例配置、初始化数据目录 mysqld --initialize-insecure、启动服务 mysqld --console、设置 root 密码。服务注册：mysqld --install 注册为 Windows 服务，net start mysql 启动。配置文件 my.ini 常用项：端口 3306、数据目录 datadir、字符集 utf8mb4、缓冲池 innodb_buffer_pool_size。

## 用户与权限管理

MySQL 用户管理：CREATE USER 创建用户；GRANT 授权；REVOKE 收回权限；DROP USER 删除。权限粒度：全局、数据库级、表级、列级。示例：CREATE USER app IDENTIFIED BY 密码; GRANT SELECT, INSERT, UPDATE, DELETE ON mydb.* TO app。安全实践：root 只在本机使用；应用用专用低权限账号；密码用强密码；定期清理无用账号。查看权限 SHOW GRANTS FOR 用户。管理用户是数据库安全的第一道防线。

## 备份与恢复

备份是数据库运维最重要的任务。逻辑备份：mysqldump 导出 SQL 语句，可跨版本恢复，数据量大时慢。物理备份：直接复制数据文件，快但要求版本一致。常用命令：mysqldump -u root -p 库名 > backup.sql 全库备份；mysqldump --single-transaction 不锁表备份 InnoDB。恢复：mysql -u root -p 库名 < backup.sql。备份策略：每日全量加实时 binlog 增量；备份验证：定期在测试库恢复演练。备份文件要异地存放。

## 索引优化

索引是查询优化的核心。B+ 树索引加速精确匹配和范围查询；联合索引按最左前缀原则生效；覆盖索引避免回表。建索引原则：WHERE、JOIN、ORDER BY 的列；区分度高的列优先；不要对低基数列（如性别）建索引；不要过度建索引（写放大）。查询优化：用 EXPLAIN 分析执行计划，看 type 是否走索引、rows 扫描行数；避免 SELECT *；避免在索引列上做函数运算。慢查询日志开启：slow_query_log=1。

## 事务与隔离级别

事务保证 ACID：原子性（Atomicity）、一致性（Consistency）、隔离性（Isolation）、持久性（Durability）。隔离级别控制并发事务的可见性：读未提交、读已提交、可重复读（MySQL 默认）、串行化。级别越高一致性越好但并发越低。脏读、不可重复读、幻读分别对应不同隔离级别要解决的问题。InnoDB 引擎支持事务，MyISAM 不支持。事务使用：BEGIN 开始、COMMIT 提交、ROLLBACK 回滚。长事务要避免（锁占用、日志膨胀）。

## 性能监控与排查

数据库变慢的排查流程：先看系统资源（CPU、内存、磁盘 IO），再看慢查询日志，最后 EXPLAIN 分析具体 SQL。常用监控：SHOW PROCESSLIST 查看当前连接；SHOW STATUS 查看状态变量；SHOW ENGINE INNODB STATUS 查看引擎状态。常见性能问题：缺索引（扫描全表）、锁等待（并发写冲突）、大事务、缓冲池太小、磁盘慢。优化优先级：先优化最慢的几条 SQL，再调参（缓冲池大小、连接数、日志大小），最后考虑架构（读写分离、分库分表）。

## 高可用与扩展

生产环境的高可用方案：主从复制（主库写、从库读，故障切换）、半同步复制（降低数据丢失窗口）、MHA/Orchestrator 自动切换、双主互备。扩展方案：读写分离（应用层路由）、分库分表（数据量大时）、缓存层（Redis 前置）。个人学习重点是理解主从复制原理：binlog 日志记录变更，从库 IO 线程拉取、SQL 线程重放。搭建主从：主库开 binlog、建复制账号，从库 CHANGE MASTER 指向主库并 START SLAVE。高可用是运维能力的进阶，但理解原理对排查问题很有帮助。